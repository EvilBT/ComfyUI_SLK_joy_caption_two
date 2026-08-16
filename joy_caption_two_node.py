import shutil
import time

import numpy as np
from torch import nn
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast, \
    AutoModelForCausalLM
from pathlib import Path
import torch
import torch.amp.autocast_mode
from PIL import Image
import os
import json

import comfy.model_management
import comfy.utils
import folder_paths
import torchvision.transforms.functional as TVF

from comfy.model_management import get_torch_device, get_free_memory

from comfy.model_management import text_encoder_dtype
from .uitls import download_hg_model, modify_json_value, clear_cache
from .joy_config import joy_config

DEVICE = get_torch_device()

# 语言枚举由 joy_config.json 的 CAPTION_LANG 驱动：中文用户/AIGODLIKE 翻译包
# 只需改配置即可增删语言，不必再动节点代码（见 CAPTION_TYPE_MAP / CAPTION_TYPE_MAP_ZH）。
CAPTION_LANGUAGES = list(joy_config.get("CAPTION_LANG") or ["English", "中文"])
DEFAULT_CAPTION_LANGUAGE = joy_config.get("DEFAULT_CAPTION_LANG") or CAPTION_LANGUAGES[0]

BASE_MODEL_PATH = Path(folder_paths.models_dir, "Joy_caption_two")

def tensor2pil(t_image: torch.Tensor)  -> Image:
    return Image.fromarray(np.clip(255.0 * t_image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8))


def build_system_prompt(language: str = "English") -> str:
    """语言相关的系统提示：中文模式显式要求只输出简体中文。

    仅靠中文 user 模板，Llama-3.1-8B 仍会回英文（尤其 Training Prompt 类任务），
    因此中文系统提示必须明确约束输出语言。
    """
    if language == "中文":
        return "你是一个专业的图像描述助手。请始终只使用简体中文回答，不要输出任何英文。"
    return "You are a helpful image captioner."


def build_caption_prompt(caption_type: str, caption_length: str, name: str = "", language: str = "English") -> str:
    """统一解析 caption_length 并拼装 prompt，消除各 generate 方法中重复的 isinstance 解析分支。

    caption_length 语义：
      - "any"/None/"None" → 不限定长度（使用模板第 0 项，无占位符）
      - 纯数字（如 "20"） → 限定词数（模板第 1 项，使用 {word_count}）
      - 形容词（如 "long"/"short"） → 限定长度（模板第 2 项，使用 {length}）
    language: "English" 使用 CAPTION_TYPE_MAP，"中文" 使用 CAPTION_TYPE_MAP_ZH
              （中文模板下，英文形容词会被映射为中文，如 long→详细）。
    """
    map_key = "CAPTION_TYPE_MAP_ZH" if language == "中文" else "CAPTION_TYPE_MAP"
    caption_type_map = joy_config[map_key]
    if caption_length in (None, "any", "None"):
        map_idx = 0
        length_token = ""
    else:
        try:
            int(caption_length)          # 数字长度
            map_idx = 1
            length_token = caption_length
        except (ValueError, TypeError):
            map_idx = 2                  # 形容词长度
            # 中文模式下把英文长度形容词翻译为中文，避免模板里混入英文词
            if language == "中文":
                length_token = joy_config.get("ZH_LENGTH", {}).get(caption_length, caption_length)
            else:
                length_token = caption_length

    prompt_str = list(caption_type_map[caption_type])[map_idx]
    # 未使用的命名占位符（如 map_idx=0 时无 {length}/{word_count}）会被 str.format 安全忽略
    prompt_str = prompt_str.format(name=name, length=length_token, word_count=length_token)
    return prompt_str

class JoyClipVisionModel:
    def __init__(self, load_device, offload_device):
        self.load_device = load_device
        self.offload_device = offload_device
        self.type = text_encoder_dtype()

        # clip
        model_id = "google/siglip-so400m-patch14-384"
        CLIP_PATH = download_hg_model(model_id, "clip")

        clip_model = AutoModel.from_pretrained(
            CLIP_PATH,
            trust_remote_code=True,
            torch_dtype=self.type
        )

        clip_model = clip_model.vision_model

        assert (BASE_MODEL_PATH / "clip_model.pt").exists()
        print("Loading VLM's custom vision model")
        checkpoint = torch.load(BASE_MODEL_PATH / "clip_model.pt", map_location='cpu', weights_only=True)
        checkpoint = {k.replace("_orig_mod.module.", ""): v for k, v in checkpoint.items()}
        clip_model.load_state_dict(checkpoint)
        del checkpoint

        clip_model.eval()
        clip_model.requires_grad_(False)
        self.model = clip_model

        # 兼容 torch>=2.11：SiglipVisionModel.device 为只读属性，
        # 不再用 ModelPatcher 包裹（它会尝试设置 model.device 触发 AttributeError）。
        # 直接 .to() 管理显存即可（clip 视觉模型很小，约 0.6GB）。
        self.model.to(self.load_device)

    def encode_image(self, pixel_values):
        # 直接确保模型在目标设备，避免 ModelPatcher 的 device setter 兼容问题
        self.model.to(self.load_device)
        vision_outputs = self.model(pixel_values=pixel_values, output_hidden_states=True)
        return vision_outputs




class ImageAdapter(nn.Module):
    def __init__(self, input_features: int, output_features: int, ln1: bool, pos_emb: bool, num_image_tokens: int, deep_extract: bool):
        super().__init__()
        self.deep_extract = deep_extract
        if self.deep_extract:
            input_features = input_features * 5

        self.linear1 = nn.Linear(input_features, output_features)
        self.activation = nn.GELU()
        self.linear2 = nn.Linear(output_features, output_features)
        self.ln1 = nn.Identity() if not ln1 else nn.LayerNorm(input_features)
        self.pos_emb = None if not pos_emb else nn.Parameter(torch.zeros(num_image_tokens, input_features))
        # Other tokens (<|image_start|>, <|image_end|>, <|eot_id|>)
        self.other_tokens = nn.Embedding(3, output_features)
        self.other_tokens.weight.data.normal_(mean=0.0, std=0.02)   # Matches HF's implementation of llama3
    def forward(self, vision_outputs: torch.Tensor):
        if self.deep_extract:
            x = torch.concat((
				vision_outputs[-2],
				vision_outputs[3],
				vision_outputs[7],
				vision_outputs[13],
				vision_outputs[20],
			), dim=-1)
            assert len(x.shape) == 3, f"Expected 3, got {len(x.shape)}"  # batch, tokens, features
            assert x.shape[-1] == vision_outputs[-2].shape[-1] * 5, f"Expected {vision_outputs[-2].shape[-1] * 5}, got {x.shape[-1]}"
        else:
            x = vision_outputs[-2]

        x = self.ln1(x)

        if self.pos_emb is not None:
            assert x.shape[-2:] == self.pos_emb.shape, f"Expected {self.pos_emb.shape}, got {x.shape[-2:]}"
            x = x + self.pos_emb

        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)

        # <|image_start|>, IMAGE, <|image_end|>
        other_tokens = self.other_tokens(torch.tensor([0, 1], device=self.other_tokens.weight.device).expand(x.shape[0], -1))
        assert other_tokens.shape == (x.shape[0], 2, x.shape[2]), f"Expected {(x.shape[0], 2, x.shape[2])}, got {other_tokens.shape}"
        x = torch.cat((other_tokens[:, 0:1], x, other_tokens[:, 1:2]), dim=1)
        return x

    def get_eot_embedding(self):
        return self.other_tokens(torch.tensor([2], device=self.other_tokens.weight.device)).squeeze(0)


class JoyImageAdapter:
    def __init__(self, load_device, offload_device):
        self.load_device = load_device
        self.offload_device = offload_device

        # Image Adapter
        adapter_path = os.path.join(BASE_MODEL_PATH, "image_adapter.pt")

        image_adapter = ImageAdapter(1152, 4096, False, False, 38,
                                     False)  # ImageAdapter(clip_model.config.hidden_size, 4096)
        image_adapter.load_state_dict(torch.load(adapter_path, map_location=self.offload_device, weights_only=True))
        img_dtype = text_encoder_dtype()
        image_adapter = image_adapter.to(img_dtype)
        image_adapter.eval()
        self.image_adapter = image_adapter

        # 同 JoyClipVisionModel：避免 ModelPatcher 的 device setter 兼容问题
        self.image_adapter.to(self.load_device)

    def embedded_image(self, hidden_states):
        self.image_adapter.to(self.load_device)
        embedded_images = self.image_adapter(hidden_states)
        embedded_images.to(self.load_device)
        return embedded_images

class JoyLLM:
    def __init__(self, load_device, offload_device, model_id):
        self.load_device = load_device
        self.offload_device = offload_device
        self.type = text_encoder_dtype()
        self.model_id = model_id
        self.current_model_id = None

        print("Loading tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(os.path.join(BASE_MODEL_PATH, "text_model"), use_fast=True)
        assert isinstance(tokenizer, PreTrainedTokenizer) or isinstance(tokenizer,
                                                                        PreTrainedTokenizerFast), f"Tokenizer is of type {type(tokenizer)}"

        self.tokenizer = tokenizer
        self.text_model = None

    def load_llm_model(self):
        if self.text_model is None or self.current_model_id != self.model_id:
            # 多模型热切换：若已加载过其它模型，先释放旧权重显存，避免
            # 新旧两份 LLM 同时驻留 GPU 造成显存残留/OOM。
            if self.text_model is not None:
                try:
                    del self.text_model
                    self.text_model = None
                    import gc
                    gc.collect()
                except Exception:
                    pass
                clear_cache()
            print(f"Loading LLM: {self.model_id}")
            LLM_PATH = download_hg_model(self.model_id, "LLM")
            text_model_path = os.path.join(BASE_MODEL_PATH, "text_model")
            modify_json_value(os.path.join(text_model_path, "adapter_config.json"), "base_model_name_or_path",
                              LLM_PATH)
            max_retries = 5  # 设置最大重试次数
            retries = 0
            while True:
                free_vram = get_free_memory()/1024/1024
                # print(f"现在的显存{retries}:{free_vram}")
                if free_vram > 6400:
                    text_model = AutoModelForCausalLM.from_pretrained(text_model_path,
                                                              device_map=self.load_device,
                                                              local_files_only=True,
                                                              trust_remote_code=True, torch_dtype=self.type)
                    text_model.eval()
                    self.text_model = text_model
                    break
                else:
                    clear_cache()
                    retries += 1
                    if retries > max_retries:
                        text_model = AutoModelForCausalLM.from_pretrained(text_model_path,
                                                                          device_map=self.load_device,
                                                                          local_files_only=True,
                                                                          trust_remote_code=True,
                                                                          torch_dtype=self.type)
                        text_model.eval()
                        self.text_model = text_model
                        break
                    time.sleep(1 + retries / 2)
            # print(f"现在呢:{get_free_memory()/1024/1024}")
            self.current_model_id = self.model_id
        return self.text_model

    def clear_gpu(self, low_vram):
        del self.text_model
        self.text_model = None
        self.current_model_id = None
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        # 注意：不再调用 clear_cache()（其内部 unload_all_models() 会卸载
        # ComfyUI 中其它所有模型，如同时运行的 Flux/SD 等）。low_vram 模式
        # 只需释放本 LLM 的显存即可，避免误伤同一进程内的其它生成任务。


class JoyTwoPipeline:
    def __init__(self, load_device, offload_device):
        self.load_device = load_device
        self.offload_device = offload_device
        self.clip_model: JoyClipVisionModel | None = None
        self.image_adapter: JoyImageAdapter | None = None
        self.llm: JoyLLM | None = None
        self.parent = None
        self.model = None

    def clearCache(self):
        self.clip_model = None
        self.image_adapter = None
        self.model = None

    def loadModels(self):
        # clip
        self.clip_model = JoyClipVisionModel(self.load_device, self.offload_device)

        self.image_adapter = JoyImageAdapter(self.load_device, self.offload_device)

    def loadLLM(self, model_id):
        if self.llm is None:
            self.llm = JoyLLM(self.load_device, self.offload_device, model_id)
        else:
            self.llm.model_id = model_id


class Joy_caption_two_load:

    def __init__(self):
        self.model = None
        self.load_device = comfy.model_management.text_encoder_device()
        self.offload_device = comfy.model_management.text_encoder_offload_device()
        self.pipeline = JoyTwoPipeline(self.load_device, self.offload_device)
        self.pipeline.parent = self

    @classmethod
    def INPUT_TYPES(s):
        models = joy_config["model"]
        return {
            "required": {
                "model": (models, ),
            }
        }

    CATEGORY = "SLK/LLM"
    RETURN_TYPES = ("JoyTwoPipeline",)
    FUNCTION = "generate"

    def loadModels(self):
        self.pipeline.loadModels()

    def generate(self, model):
        if self.model is None or self.model != model or self.pipeline is None:
            self.model = model
            self.loadModels()
        self.pipeline.model = model
        return (self.pipeline,)


class Joy_caption_two:

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        caption_lengths = list(joy_config["CAPTION_LENGTH"])
        caption_types = list(joy_config["CAPTION_TYPE_MAP"].keys())
        return {
            "required": {
                "joy_two_pipeline": ("JoyTwoPipeline",),
                "image": ("IMAGE",),
                "caption_type": (caption_types, {}),
                "caption_language": (CAPTION_LANGUAGES, {"default": DEFAULT_CAPTION_LANGUAGE}),
                "caption_length": (caption_lengths, {"default": "long"}),
                "low_vram": ("BOOLEAN", {"default": False}),
            }
        }

    CATEGORY = "SLK/LLM"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "generate"

    def generate(self, joy_two_pipeline: JoyTwoPipeline, image, caption_type, caption_length, caption_language, low_vram):
        torch.cuda.empty_cache()

        if joy_two_pipeline.clip_model is None:
            joy_two_pipeline.parent.loadModels()

        # 统一解析 caption_length 并拼装 prompt（"any"/数字/形容词 三类，支持中英）
        prompt_str = build_caption_prompt(caption_type, caption_length, "", caption_language)

        # For debugging
        # print(f"Prompt: {prompt_str}")

        # Preprocess image
        # NOTE: I found the default processor for so400M to have worse results than just using PIL directly
        # image = clip_processor(images=input_image, return_tensors='pt').pixel_values
        image = tensor2pil(image)
        image = image.resize((384, 384), Image.LANCZOS)
        pixel_values = TVF.pil_to_tensor(image).unsqueeze(0) / 255.0
        pixel_values = TVF.normalize(pixel_values, [0.5], [0.5])
        pixel_values = pixel_values.to(joy_two_pipeline.load_device)

        # Embed image
        # This results in Batch x Image Tokens x Features
        with torch.amp.autocast_mode.autocast('cuda', enabled=True):
            vision_outputs = joy_two_pipeline.clip_model.encode_image(pixel_values)
            embedded_images = joy_two_pipeline.image_adapter.embedded_image(vision_outputs.hidden_states)

        # 不再在 low_vram 下调用 clear_cache()：它会 unload_all_models() 误伤
        # 同进程内其它生成模型。pixel_values 显存由后续常规回收即可。
        if low_vram:
            pixel_values.to(joy_two_pipeline.offload_device)

        # Build the conversation
        system_prompt = build_system_prompt(caption_language)
        convo = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": prompt_str,
            },
        ]

        joy_two_pipeline.loadLLM(joy_two_pipeline.model)

        tokenizer = joy_two_pipeline.llm.tokenizer
        # Format the conversation
        convo_string = tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)
        assert isinstance(convo_string, str)

        # Tokenize the conversation
        # prompt_str is tokenized separately so we can do the calculations below
        convo_tokens = tokenizer.encode(convo_string, return_tensors="pt", add_special_tokens=False, truncation=False)
        prompt_tokens = tokenizer.encode(prompt_str, return_tensors="pt", add_special_tokens=False, truncation=False)
        assert isinstance(convo_tokens, torch.Tensor) and isinstance(prompt_tokens, torch.Tensor)
        convo_tokens = convo_tokens.squeeze(0)  # Squeeze just to make the following easier
        prompt_tokens = prompt_tokens.squeeze(0)

        # Calculate where to inject the image
        eot_id_indices = (convo_tokens == tokenizer.convert_tokens_to_ids("<|eot_id|>")).nonzero(as_tuple=True)[
            0].tolist()
        assert len(eot_id_indices) == 2, f"Expected 2 <|eot_id|> tokens, got {len(eot_id_indices)}"

        preamble_len = eot_id_indices[1] - prompt_tokens.shape[0]  # Number of tokens before the prompt


        text_model = joy_two_pipeline.llm.load_llm_model()
        # Embed the tokens
        convo_embeds = text_model.model.embed_tokens(convo_tokens.unsqueeze(0).to(joy_two_pipeline.load_device))

        # Construct the input
        input_embeds = torch.cat([
            convo_embeds[:, :preamble_len],  # Part before the prompt
            embedded_images.to(dtype=convo_embeds.dtype),  # Image
            convo_embeds[:, preamble_len:],  # The prompt and anything after it
        ], dim=1).to(joy_two_pipeline.load_device)

        input_ids = torch.cat([
            convo_tokens[:preamble_len].unsqueeze(0),
            torch.zeros((1, embedded_images.shape[1]), dtype=torch.long),
            # Dummy tokens for the image (TODO: Should probably use a special token here so as not to confuse any generation algorithms that might be inspecting the input)
            convo_tokens[preamble_len:].unsqueeze(0),
        ], dim=1).to(joy_two_pipeline.load_device)
        attention_mask = torch.ones_like(input_ids)

        # Debugging
        # print(f"Input to model: {repr(tokenizer.decode(input_ids[0]))}")

        # generate_ids = text_model.generate(input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, max_new_tokens=300, do_sample=False, suppress_tokens=None)
        # generate_ids = text_model.generate(input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, max_new_tokens=300, do_sample=True, top_k=10, temperature=0.5, suppress_tokens=None)
        generate_ids = text_model.generate(input_ids, inputs_embeds=input_embeds, attention_mask=attention_mask,
                                           max_new_tokens=300, do_sample=True,
                                           suppress_tokens=None)  # Uses the default which is temp=0.6, top_p=0.9

        # Trim off the prompt
        generate_ids = generate_ids[:, input_ids.shape[1]:]
        if generate_ids[0][-1] == tokenizer.eos_token_id or generate_ids[0][-1] == tokenizer.convert_tokens_to_ids(
                "<|eot_id|>"):
            generate_ids = generate_ids[:, :-1]

        caption = tokenizer.batch_decode(generate_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]

        joy_two_pipeline.llm.clear_gpu(low_vram)

        return (caption.strip(), )

class Joy_caption_two_advanced:

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        caption_lengths = list(joy_config["CAPTION_LENGTH"])
        caption_types = list(joy_config["CAPTION_TYPE_MAP"].keys())
        return {
            "required": {
                "joy_two_pipeline": ("JoyTwoPipeline",),
                "image": ("IMAGE",),
                "extra_options": ("Extra_Options", ),
                "caption_type": (caption_types, {}),
                "caption_language": (CAPTION_LANGUAGES, {"default": DEFAULT_CAPTION_LANGUAGE}),
                "caption_length": (caption_lengths, {"default": "long"}),
                "name": ("STRING", {"default": ""}),
                "custom_prompt": ("STRING", {"default": ""}),
                "low_vram": ("BOOLEAN", {"default": False}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    CATEGORY = "SLK/LLM"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "generate"

    def generate(self, joy_two_pipeline: JoyTwoPipeline, image, extra_options, caption_type, caption_length, caption_language, name, custom_prompt, low_vram, top_p, temperature):
        torch.cuda.empty_cache()

        if joy_two_pipeline.clip_model == None:
            joy_two_pipeline.parent.loadModels()

        # 统一解析 caption_length 并拼装 prompt（"any"/数字/形容词 三类，含 name，支持中英）
        prompt_str = build_caption_prompt(caption_type, caption_length, name, caption_language)

        # Add extra options
        if len(extra_options) > 0:
            prompt_str += " " + " ".join(extra_options)

        if custom_prompt.strip() != "":
            prompt_str = custom_prompt.strip()

        # For debugging
        print(f"Prompt: {prompt_str}")

        # Preprocess image
        # NOTE: I found the default processor for so400M to have worse results than just using PIL directly
        # image = clip_processor(images=input_image, return_tensors='pt').pixel_values
        image = tensor2pil(image)
        image = image.resize((384, 384), Image.LANCZOS)
        pixel_values = TVF.pil_to_tensor(image).unsqueeze(0) / 255.0
        pixel_values = TVF.normalize(pixel_values, [0.5], [0.5])
        pixel_values = pixel_values.to(joy_two_pipeline.load_device)

        # Embed image
        # This results in Batch x Image Tokens x Features
        with torch.amp.autocast_mode.autocast('cuda', enabled=True):
            vision_outputs = joy_two_pipeline.clip_model.encode_image(pixel_values)
            embedded_images = joy_two_pipeline.image_adapter.embedded_image(vision_outputs.hidden_states)

        # 不再在 low_vram 下调用 clear_cache()：它会 unload_all_models() 误伤
        # 同进程内其它生成模型。pixel_values 显存由后续常规回收即可。
        if low_vram:
            pixel_values.to(joy_two_pipeline.offload_device)

        # Build the conversation
        system_prompt = build_system_prompt(caption_language)
        print(f"[JoyCaption advanced] language={caption_language!r} system_prompt={system_prompt!r}")
        convo = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": prompt_str,
            },
        ]

        joy_two_pipeline.loadLLM(joy_two_pipeline.model)

        tokenizer = joy_two_pipeline.llm.tokenizer
        # Format the conversation
        convo_string = tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)
        assert isinstance(convo_string, str)

        # Tokenize the conversation
        # prompt_str is tokenized separately so we can do the calculations below
        convo_tokens = tokenizer.encode(convo_string, return_tensors="pt", add_special_tokens=False, truncation=False)
        prompt_tokens = tokenizer.encode(prompt_str, return_tensors="pt", add_special_tokens=False, truncation=False)
        assert isinstance(convo_tokens, torch.Tensor) and isinstance(prompt_tokens, torch.Tensor)
        convo_tokens = convo_tokens.squeeze(0)  # Squeeze just to make the following easier
        prompt_tokens = prompt_tokens.squeeze(0)

        # Calculate where to inject the image
        eot_id_indices = (convo_tokens == tokenizer.convert_tokens_to_ids("<|eot_id|>")).nonzero(as_tuple=True)[
            0].tolist()
        assert len(eot_id_indices) == 2, f"Expected 2 <|eot_id|> tokens, got {len(eot_id_indices)}"

        preamble_len = eot_id_indices[1] - prompt_tokens.shape[0]  # Number of tokens before the prompt


        text_model = joy_two_pipeline.llm.load_llm_model()
        # Embed the tokens
        convo_embeds = text_model.model.embed_tokens(convo_tokens.unsqueeze(0).to(joy_two_pipeline.load_device))
        # Construct the input
        input_embeds = torch.cat([
            convo_embeds[:, :preamble_len],  # Part before the prompt
            embedded_images.to(dtype=convo_embeds.dtype),  # Image
            convo_embeds[:, preamble_len:],  # The prompt and anything after it
        ], dim=1).to(joy_two_pipeline.load_device)

        input_ids = torch.cat([
            convo_tokens[:preamble_len].unsqueeze(0),
            torch.zeros((1, embedded_images.shape[1]), dtype=torch.long),
            # Dummy tokens for the image (TODO: Should probably use a special token here so as not to confuse any generation algorithms that might be inspecting the input)
            convo_tokens[preamble_len:].unsqueeze(0),
        ], dim=1).to(joy_two_pipeline.load_device)
        attention_mask = torch.ones_like(input_ids)

        # Debugging
        # print(f"Input to model: {repr(tokenizer.decode(input_ids[0]))}")

        # generate_ids = text_model.generate(input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, max_new_tokens=300, do_sample=False, suppress_tokens=None)
        # generate_ids = text_model.generate(input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, max_new_tokens=300, do_sample=True, top_k=10, temperature=0.5, suppress_tokens=None)
        generate_ids = text_model.generate(input_ids, inputs_embeds=input_embeds, attention_mask=attention_mask,
                                           max_new_tokens=300, do_sample=True,
                                           top_p=top_p, temperature=temperature,
                                           suppress_tokens=None)  # Uses the default which is temp=0.6, top_p=0.9

        # Trim off the prompt
        generate_ids = generate_ids[:, input_ids.shape[1]:]
        if generate_ids[0][-1] == tokenizer.eos_token_id or generate_ids[0][-1] == tokenizer.convert_tokens_to_ids(
                "<|eot_id|>"):
            generate_ids = generate_ids[:, :-1]

        caption = tokenizer.batch_decode(generate_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]

        joy_two_pipeline.llm.clear_gpu(low_vram)

        return (caption.strip(), )

class Batch_joy_caption_two:

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        caption_lengths = list(joy_config["CAPTION_LENGTH"])
        caption_types = list(joy_config["CAPTION_TYPE_MAP"].keys())
        return {
            "required": {
                "joy_two_pipeline": ("JoyTwoPipeline",),
                "input_dir": ("STRING", {"default": ""}),
                "output_dir": ("STRING", {"default": ""}),
                "caption_type": (caption_types, {}),
                "caption_language": (CAPTION_LANGUAGES, {"default": DEFAULT_CAPTION_LANGUAGE}),
                "caption_length": (caption_lengths, {"default": "long"}),
                "low_vram": ("BOOLEAN", {"default": False}),
                "output_format": (["txt", "json", "both"], {"default": "txt"}),
                "summary_name": ("STRING", {"default": "captions_summary.json"}),
            }
        }

    CATEGORY = "SLK/LLM"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "generate"

    def generate_caption(self, joy_two_pipeline: JoyTwoPipeline, image, prompt, low_vram=True, language="English"):
        torch.cuda.empty_cache()
        pixel_values = TVF.pil_to_tensor(image).unsqueeze(0) / 255.0
        pixel_values = TVF.normalize(pixel_values, [0.5], [0.5])
        pixel_values = pixel_values.to(joy_two_pipeline.load_device)

        # Embed image
        # This results in Batch x Image Tokens x Features
        with torch.amp.autocast_mode.autocast('cuda', enabled=True):
            vision_outputs = joy_two_pipeline.clip_model.encode_image(pixel_values)
            embedded_images = joy_two_pipeline.image_adapter.embedded_image(vision_outputs.hidden_states)

        # 不再在 low_vram 下调用 clear_cache()：它会 unload_all_models() 误伤
        # 同进程内其它生成模型。pixel_values 显存由后续常规回收即可。
        if low_vram:
            pixel_values.to(joy_two_pipeline.offload_device)

        # Build the conversation
        system_prompt = build_system_prompt(language)
        convo = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        joy_two_pipeline.loadLLM(joy_two_pipeline.model)

        tokenizer = joy_two_pipeline.llm.tokenizer
        # Format the conversation
        convo_string = tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)
        assert isinstance(convo_string, str)

        # Tokenize the conversation
        # prompt_str is tokenized separately so we can do the calculations below
        convo_tokens = tokenizer.encode(convo_string, return_tensors="pt", add_special_tokens=False, truncation=False)
        prompt_tokens = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
        assert isinstance(convo_tokens, torch.Tensor) and isinstance(prompt_tokens, torch.Tensor)
        convo_tokens = convo_tokens.squeeze(0)  # Squeeze just to make the following easier
        prompt_tokens = prompt_tokens.squeeze(0)

        # Calculate where to inject the image
        eot_id_indices = (convo_tokens == tokenizer.convert_tokens_to_ids("<|eot_id|>")).nonzero(as_tuple=True)[
            0].tolist()
        assert len(eot_id_indices) == 2, f"Expected 2 <|eot_id|> tokens, got {len(eot_id_indices)}"

        preamble_len = eot_id_indices[1] - prompt_tokens.shape[0]  # Number of tokens before the prompt

        text_model = joy_two_pipeline.llm.load_llm_model()
        # Embed the tokens
        convo_embeds = text_model.model.embed_tokens(convo_tokens.unsqueeze(0).to(joy_two_pipeline.load_device))
        # Construct the input
        input_embeds = torch.cat([
            convo_embeds[:, :preamble_len],  # Part before the prompt
            embedded_images.to(dtype=convo_embeds.dtype),  # Image
            convo_embeds[:, preamble_len:],  # The prompt and anything after it
        ], dim=1).to(joy_two_pipeline.load_device)

        input_ids = torch.cat([
            convo_tokens[:preamble_len].unsqueeze(0),
            torch.zeros((1, embedded_images.shape[1]), dtype=torch.long),
            # Dummy tokens for the image (TODO: Should probably use a special token here so as not to confuse any generation algorithms that might be inspecting the input)
            convo_tokens[preamble_len:].unsqueeze(0),
        ], dim=1).to(joy_two_pipeline.load_device)
        attention_mask = torch.ones_like(input_ids)

        # Debugging
        # print(f"Input to model: {repr(tokenizer.decode(input_ids[0]))}")

        # generate_ids = text_model.generate(input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, max_new_tokens=300, do_sample=False, suppress_tokens=None)
        # generate_ids = text_model.generate(input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, max_new_tokens=300, do_sample=True, top_k=10, temperature=0.5, suppress_tokens=None)
        generate_ids = text_model.generate(input_ids, inputs_embeds=input_embeds, attention_mask=attention_mask,
                                           max_new_tokens=300, do_sample=True,
                                           suppress_tokens=None)  # Uses the default which is temp=0.6, top_p=0.9

        # Trim off the prompt
        generate_ids = generate_ids[:, input_ids.shape[1]:]
        if generate_ids[0][-1] == tokenizer.eos_token_id or generate_ids[0][-1] == tokenizer.convert_tokens_to_ids(
                "<|eot_id|>"):
            generate_ids = generate_ids[:, :-1]

        caption = tokenizer.batch_decode(generate_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]

        return caption.strip()

    def generate(self, joy_two_pipeline: JoyTwoPipeline, input_dir, output_dir, caption_type, caption_length,
                 caption_language, low_vram, output_format="txt", summary_name="captions_summary.json"):
        torch.cuda.empty_cache()

        if joy_two_pipeline.clip_model == None:
            joy_two_pipeline.parent.loadModels()

        # 统一解析 caption_length 并拼装 prompt（"any"/数字/形容词 三类，支持中英）
        prompt_str = build_caption_prompt(caption_type, caption_length, "", caption_language)

        # For debugging
        print(f"Prompt: {prompt_str}")

        if output_dir is None or output_dir.strip() == "":
            output_dir = input_dir
        # #9 输出目录不存在时自动创建（支持输出到指定子目录）
        os.makedirs(output_dir, exist_ok=True)

        finished_image_count = 0
        error_image_count = 0
        image_count = 0
        error_files = []
        summary = {}  # #9 JSON 汇总： {图片文件名: caption}

        for filename in os.listdir(input_dir):
            if filename.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".webp")):
                image_count += 1

        pbar = comfy.utils.ProgressBar(image_count)
        step = 0
        for filename in os.listdir(input_dir):
            if filename.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".webp")):
                image_path = os.path.join(input_dir, filename)
                stem = os.path.splitext(filename)[0]
                text_path = os.path.join(output_dir, stem + '.txt')

                try:
                    print(f"打开{image_path}")
                    with Image.open(image_path) as img:
                        if img.mode == 'RGBA':
                            img = img.convert('RGB')
                        image = img.resize((384, 384), Image.LANCZOS)
                        caption = self.generate_caption(joy_two_pipeline, image, prompt_str, low_vram, caption_language)
                        # #9 按 output_format 落盘
                        if output_format in ("txt", "both"):
                            with open(text_path, 'w', encoding='utf-8') as f:
                                f.write(caption)
                        if output_format in ("json", "both"):
                            summary[filename] = caption
                    finished_image_count += 1
                except Exception as e:
                    # 单张失败不影响整批：记录文件名并继续处理后续图片
                    print(f"Error processing {filename} :{e}")
                    error_image_count += 1
                    error_files.append(filename)
                finally:
                    step += 1
                    # 进度条在每张处理完成后更新，反映真实进度
                    pbar.update_absolute(step, image_count)


        # Preprocess image
        # NOTE: I found the default processor for so400M to have worse results than just using PIL directly
        # image = clip_processor(images=input_image, return_tensors='pt').pixel_values

        joy_two_pipeline.llm.clear_gpu(low_vram)

        # #9 写出 JSON 汇总文件
        if output_format in ("json", "both") and summary_name.strip():
            summary_path = os.path.join(output_dir, summary_name.strip())
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)

        if image_count == 0:
            result_msg = "result: 输入目录中未找到支持的图片文件"
        elif error_image_count == 0:
            result_msg = f"result: finished count: {finished_image_count}, error count: 0"
        else:
            result_msg = (f"result: finished count: {finished_image_count}, error count: {error_image_count}\n"
                          f"失败文件: {', '.join(error_files)}")
        return (result_msg, )

class Batch_joy_caption_two_advanced:

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        caption_lengths = list(joy_config["CAPTION_LENGTH"])
        caption_types = list(joy_config["CAPTION_TYPE_MAP"].keys())
        return {
            "required": {
                "joy_two_pipeline": ("JoyTwoPipeline",),
                "input_dir": ("STRING", {"default": ""}),
                "output_dir": ("STRING", {"default": ""}),
                "rename": ("BOOLEAN", {"default": False}),
                "prefix_name": ("STRING", {"default": ""}),
                "start_index": ("INT", {"default": 1, "min": 0, "max": 9999999, "step": 1}),
                "extra_options": ("Extra_Options", ),
                "caption_type": (caption_types, {}),
                "caption_language": (CAPTION_LANGUAGES, {"default": DEFAULT_CAPTION_LANGUAGE}),
                "caption_length": (caption_lengths, {"default": "long"}),
                "name": ("STRING", {"default": ""}),
                "custom_prompt": ("STRING", {"default": ""}),
                "low_vram": ("BOOLEAN", {"default": False}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01}),
                "prefix_caption": ("STRING", {"default": ""}),
                "suffix_caption": ("STRING", {"default": ""}),
                "output_format": (["txt", "json", "both"], {"default": "txt"}),
                "summary_name": ("STRING", {"default": "captions_summary.json"}),
            }
        }

    CATEGORY = "SLK/LLM"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "generate"

    def generate_caption(self, joy_two_pipeline: JoyTwoPipeline, image, prompt, top_p=0.9, temperature=0.6, low_vram=True, language="English"):
        torch.cuda.empty_cache()
        pixel_values = TVF.pil_to_tensor(image).unsqueeze(0) / 255.0
        pixel_values = TVF.normalize(pixel_values, [0.5], [0.5])
        pixel_values = pixel_values.to(joy_two_pipeline.load_device)

        # Embed image
        # This results in Batch x Image Tokens x Features
        with torch.amp.autocast_mode.autocast('cuda', enabled=True):
            vision_outputs = joy_two_pipeline.clip_model.encode_image(pixel_values)
            embedded_images = joy_two_pipeline.image_adapter.embedded_image(vision_outputs.hidden_states)

        # 不再在 low_vram 下调用 clear_cache()：它会 unload_all_models() 误伤
        # 同进程内其它生成模型。pixel_values 显存由后续常规回收即可。
        if low_vram:
            pixel_values.to(joy_two_pipeline.offload_device)

        # Build the conversation
        system_prompt = build_system_prompt(language)
        convo = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        joy_two_pipeline.loadLLM(joy_two_pipeline.model)

        tokenizer = joy_two_pipeline.llm.tokenizer
        # Format the conversation
        convo_string = tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)
        assert isinstance(convo_string, str)

        # Tokenize the conversation
        # prompt_str is tokenized separately so we can do the calculations below
        convo_tokens = tokenizer.encode(convo_string, return_tensors="pt", add_special_tokens=False, truncation=False)
        prompt_tokens = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
        assert isinstance(convo_tokens, torch.Tensor) and isinstance(prompt_tokens, torch.Tensor)
        convo_tokens = convo_tokens.squeeze(0)  # Squeeze just to make the following easier
        prompt_tokens = prompt_tokens.squeeze(0)

        # Calculate where to inject the image
        eot_id_indices = (convo_tokens == tokenizer.convert_tokens_to_ids("<|eot_id|>")).nonzero(as_tuple=True)[
            0].tolist()
        assert len(eot_id_indices) == 2, f"Expected 2 <|eot_id|> tokens, got {len(eot_id_indices)}"

        preamble_len = eot_id_indices[1] - prompt_tokens.shape[0]  # Number of tokens before the prompt

        text_model = joy_two_pipeline.llm.load_llm_model()
        # Embed the tokens
        convo_embeds = text_model.model.embed_tokens(convo_tokens.unsqueeze(0).to(joy_two_pipeline.load_device))
        # Construct the input
        input_embeds = torch.cat([
            convo_embeds[:, :preamble_len],  # Part before the prompt
            embedded_images.to(dtype=convo_embeds.dtype),  # Image
            convo_embeds[:, preamble_len:],  # The prompt and anything after it
        ], dim=1).to(joy_two_pipeline.load_device)

        input_ids = torch.cat([
            convo_tokens[:preamble_len].unsqueeze(0),
            torch.zeros((1, embedded_images.shape[1]), dtype=torch.long),
            # Dummy tokens for the image (TODO: Should probably use a special token here so as not to confuse any generation algorithms that might be inspecting the input)
            convo_tokens[preamble_len:].unsqueeze(0),
        ], dim=1).to(joy_two_pipeline.load_device)
        attention_mask = torch.ones_like(input_ids)

        # Debugging
        # print(f"Input to model: {repr(tokenizer.decode(input_ids[0]))}")

        # generate_ids = text_model.generate(input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, max_new_tokens=300, do_sample=False, suppress_tokens=None)
        # generate_ids = text_model.generate(input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, max_new_tokens=300, do_sample=True, top_k=10, temperature=0.5, suppress_tokens=None)
        generate_ids = text_model.generate(input_ids, inputs_embeds=input_embeds, attention_mask=attention_mask,
                                           max_new_tokens=300, do_sample=True,
                                           top_p=top_p, temperature=temperature,
                                           suppress_tokens=None)  # Uses the default which is temp=0.6, top_p=0.9

        # Trim off the prompt
        generate_ids = generate_ids[:, input_ids.shape[1]:]
        if generate_ids[0][-1] == tokenizer.eos_token_id or generate_ids[0][-1] == tokenizer.convert_tokens_to_ids(
                "<|eot_id|>"):
            generate_ids = generate_ids[:, :-1]

        caption = tokenizer.batch_decode(generate_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]

        return caption.strip()

    def generate(self, joy_two_pipeline: JoyTwoPipeline, input_dir, output_dir, rename, prefix_name, start_index,
                 extra_options, caption_type, caption_length, caption_language, name, custom_prompt, low_vram, top_p, temperature,
                 prefix_caption, suffix_caption, output_format="txt", summary_name="captions_summary.json"):
        torch.cuda.empty_cache()

        if joy_two_pipeline.clip_model == None:
            joy_two_pipeline.parent.loadModels()

        # 统一解析 caption_length 并拼装 prompt（"any"/数字/形容词 三类，含 name，支持中英）
        prompt_str = build_caption_prompt(caption_type, caption_length, name, caption_language)

        # Add extra options
        if len(extra_options) > 0:
            prompt_str += " " + " ".join(extra_options)

        if custom_prompt.strip() != "":
            prompt_str = custom_prompt.strip()

        # For debugging
        print(f"Prompt: {prompt_str}")

        if output_dir is None or output_dir.strip() == "":
            output_dir = input_dir
        # #9 输出目录不存在时自动创建（支持输出到指定子目录）
        os.makedirs(output_dir, exist_ok=True)

        finished_image_count = 0
        error_image_count = 0
        image_count = 0
        error_files = []
        summary = {}  # #9 JSON 汇总： {图片文件名: caption}

        for filename in os.listdir(input_dir):
            if filename.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".webp")):
                image_count += 1

        pbar = comfy.utils.ProgressBar(image_count)
        step = 0
        for filename in os.listdir(input_dir):
            if filename.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".webp")):
                image_path = os.path.join(input_dir, filename)
                text_path = os.path.join(output_dir, os.path.splitext(filename)[0] + '.txt')

                try:
                    print(f"打开{image_path}")
                    with Image.open(image_path) as img:
                        if img.mode == 'RGBA':
                            image = img.convert('RGB').resize((384, 384), Image.LANCZOS)
                        else:
                            image = img.resize((384, 384), Image.LANCZOS)
                        caption = self.generate_caption(joy_two_pipeline, image, prompt_str, top_p, temperature, caption_language)
                        if prefix_caption:
                            caption = f"{prefix_caption} {caption}"
                        if suffix_caption:
                            caption = f"{caption} {suffix_caption}"
                        final_name = filename
                        if rename:
                            new_filename = f"{prefix_name}_{start_index + finished_image_count}{os.path.splitext(filename)[1]}"
                            new_image_path = os.path.join(output_dir, new_filename)
                            shutil.copyfile(image_path, new_image_path)
                            text_path = os.path.join(output_dir, os.path.splitext(new_filename)[0] + '.txt')
                            final_name = new_filename

                        # #9 按 output_format 落盘
                        if output_format in ("txt", "both"):
                            with open(text_path, 'w', encoding='utf-8') as f:
                                f.write(caption)
                        if output_format in ("json", "both"):
                            summary[final_name] = caption
                    finished_image_count += 1
                except Exception as e:
                    # 单张失败不影响整批：记录文件名并继续处理后续图片
                    print(f"Error processing {filename} :{e}")
                    error_image_count += 1
                    error_files.append(filename)
                finally:
                    step += 1
                    # 进度条在每张处理完成后更新，反映真实进度
                    pbar.update_absolute(step, image_count)


        # Preprocess image
        # NOTE: I found the default processor for so400M to have worse results than just using PIL directly
        # image = clip_processor(images=input_image, return_tensors='pt').pixel_values

        joy_two_pipeline.llm.clear_gpu(low_vram)

        # #9 写出 JSON 汇总文件
        if output_format in ("json", "both") and summary_name.strip():
            summary_path = os.path.join(output_dir, summary_name.strip())
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)

        if image_count == 0:
            result_msg = "result: 输入目录中未找到支持的图片文件"
        elif error_image_count == 0:
            result_msg = f"result: finished count: {finished_image_count}, error count: 0"
        else:
            result_msg = (f"result: finished count: {finished_image_count}, error count: {error_image_count}\n"
                          f"失败文件: {', '.join(error_files)}")
        return (result_msg, )

class Joy_extra_options:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        options = list(joy_config["EXTRA_OPTIONS"])
        required = {}
        for option in options:
            required[option] = ("BOOLEAN", {"default": False})
        return {
            "required": required
        }

    CATEGORY = "SLK/LLM"
    RETURN_TYPES = ("Extra_Options",)
    FUNCTION = "run"

    def run(self, **kwargs):
        # 转为列表
        options_selected = list(kwargs.values())
        options = list(joy_config["EXTRA_OPTIONS"])
        values = []
        for selected, option in zip(options_selected, options):
            if selected:
                values.append(option)
        return (values, )


class Joy_caption_two_output:
    """原生文本输出/预览节点：将 caption 结果在 ComfyUI 界面直接展示（OUTPUT_NODE），
    并可选写入 txt 文件。可与 Joy_caption_two / Batch 节点的 STRING 输出相连。
    """

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "file_path": ("STRING", {"default": "", "multiline": False}),
            }
        }

    CATEGORY = "SLK/LLM"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "run"
    OUTPUT_NODE = True

    def run(self, text, file_path=""):
        # 可选落盘：传入文件路径则写入（目录不存在时自动创建）
        if file_path and file_path.strip():
            fp = file_path.strip()
            parent = os.path.dirname(fp)
            if parent and not os.path.exists(parent):
                os.makedirs(parent, exist_ok=True)
            with open(fp, "w", encoding="utf-8") as f:
                f.write(text)

        # OUTPUT_NODE：通过 ui 在界面预览文本；result 继续向下游传递
        return {
            "ui": {"text": (text,)},
            "result": (text,)
        }