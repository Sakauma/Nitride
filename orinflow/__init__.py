from __future__ import annotations

import nn
from nn import (
    Graph,
    Tensor,
    cuda_gdn_wy_reset_stats,
    cuda_gdn_wy_set_policy,
    cuda_gdn_wy_stats,
    cuda_nsa_reset_stats,
    cuda_nsa_set_policy,
    cuda_nsa_int4_reset_stats,
    cuda_nsa_int4_stats,
    cuda_vision_tc_reset_stats,
    cuda_vision_tc_set_policy,
    cuda_vision_tc_stats,
    cuda_nsa_stats,
    load_cuda_backend,
    unload_cuda_backend,
)
from nn.arch_ops import GatedDeltaNet, NSABlockSparseAttention
from nn.llm_ops import PagedNSAAttention, PagedNSAKVInt4Attention
from nn.vision_quant_tc import SUPPORTED_VISION_QUANT_MODES, VisionLinearTC
from nn.c_graph_executor import try_compile_c_arena_plan as compile_c_executable
from nn.gguf_converter import GGUFArchive, convert_gguf_to_otplan
from nn.hadamard_lora import (
    apply_offline_hadamard_rotation,
    calibrate_awq_pair_scales,
    export_lora_to_otlora,
    fwht_numpy,
    fwht_tensor,
)
from nn.hf_converter import convert_hf_safetensors_to_otplan, stream_hf_safetensors_to_otplan
from nn.json_grammar import JsonSchemaConstraint
from nn.otplan import OTLoraAdapter, OTPlanSession, PrefixKVCache, export_graph_to_otplan
from nn.paged_scheduler import ContinuousBatchEngine, HadamardINT4PagedKVCachePool, PagedKVCachePool
from nn.qwen_hybrid_mtp import (
    QwenHybridMTPSession,
    build_synthetic_qwen3_8_hybrid_checkpoint,
    convert_hf_qwen_mtp_to_otplan,
    export_qwen_hybrid_and_mtp_bundle,
)
from nn.qwen_vl_hybrid_mtp import (
    QwenVLHybridMTPSession,
    QwenVLHybridMTPStreamEvent,
    build_synthetic_qwen3_8_vl_hybrid_checkpoint,
    export_qwen_vl_hybrid_mtp_bundle,
)
from nn.vlm_pipeline import (
    DraftSpeculativeSession,
    MultimodalVLMSession,
    export_audio_encoder_to_otplan,
    export_multimodal_llm_to_otplan,
    export_vision_encoder_to_otplan,
)
from nn.vlm_quant_tools import BPETokenizer
from orinflow.benchmark import (
    ORIN_HARDWARE_PROFILES,
    benchmark_gated_deltanet_prefill,
    benchmark_int4_paged_nsa_attention,
    benchmark_nsa_block_sparse_attention,
    benchmark_vision_encoders_quant_tc,
    evaluate_otplan_perplexity_and_roofline,
)
from orinflow.orin_profiler import (
    OrinUmaMonitor,
    classify_uma_pressure,
    collect_operator_hotspots,
    evaluate_orin_acceptance_gates,
    export_perfetto_trace_json,
    is_operator_profiler_enabled,
    probe_jetpack6_environment,
    profile_multimodal_e2e_chain,
    reset_operator_profiler,
    reset_uma_peak,
    sample_uma_watermark,
    set_operator_profiler,
)

__framework__ = "OrinFlow"
__version__ = "1.0.0"
__abi_version__ = 13

Session = OTPlanSession
Tokenizer = BPETokenizer
LoraAdapter = OTLoraAdapter
PagedKVBlockManager = PagedKVCachePool
JsonGrammarConstraint = JsonSchemaConstraint
convert_hf = convert_hf_safetensors_to_otplan
convert_gguf = convert_gguf_to_otplan
compile_onnx_graph = export_graph_to_otplan

from nn.qwen_vl_tower import (
    QWEN_IMAGE_TOKEN_ID,
    QWEN_VIDEO_TOKEN_ID,
    QWEN_VISION_END_ID,
    QWEN_VISION_START_ID,
    QwenVLMediaProcessor,
    QwenVLMultimodalSession,
    build_qwen_vl_mrope_position_ids,
    build_vit_2d_rotary_pos_ids,
    convert_hf_qwen_vision_tower_to_otplan,
    export_qwen_vl_language_backbone_to_otplan,
    export_qwen_vl_vision_tower_to_otplan,
    prune_visual_tokens_dart,
    smart_resize_hw,
)

from nn.dinov3_sam2 import (
    DinoV3FeatureSession,
    DinoV3ImageProcessor,
    Sam2StreamingMemoryBank,
    Sam2VideoSession,
    build_dinov3_inv_freq,
    convert_hf_dinov3_to_otplan,
    encode_sam2_sparse_prompts,
    export_dinov3_to_otplan,
    export_sam2_pipeline_to_otplan_bundle,
)

__all__ = [
    "__framework__",
    "__version__",
    "__abi_version__",
    "nn",
    "Tensor",
    "Graph",
    "GatedDeltaNet",
    "NSABlockSparseAttention",
    "PagedNSAAttention",
    "Session",
    "OTPlanSession",
    "LoraAdapter",
    "OTLoraAdapter",
    "apply_offline_hadamard_rotation",
    "calibrate_awq_pair_scales",
    "export_lora_to_otlora",
    "fwht_numpy",
    "fwht_tensor",
    "Tokenizer",
    "BPETokenizer",
    "PrefixKVCache",
    "PagedKVCachePool",
    "PagedKVBlockManager",
    "ContinuousBatchEngine",
    "JsonSchemaConstraint",
    "JsonGrammarConstraint",
    "MultimodalVLMSession",
    "DraftSpeculativeSession",
    "QwenHybridMTPSession",
    "QwenVLHybridMTPSession",
    "QwenVLHybridMTPStreamEvent",
    "build_synthetic_qwen3_8_vl_hybrid_checkpoint",
    "export_qwen_vl_hybrid_mtp_bundle",
    "build_synthetic_qwen3_8_hybrid_checkpoint",
    "convert_hf_qwen_mtp_to_otplan",
    "export_qwen_hybrid_and_mtp_bundle",
    "GGUFArchive",
    "convert_hf",
    "convert_gguf",
    "stream_hf_safetensors_to_otplan",
    "export_graph_to_otplan",
    "compile_onnx_graph",
    "compile_c_executable",
    "export_vision_encoder_to_otplan",
    "export_audio_encoder_to_otplan",
    "export_multimodal_llm_to_otplan",
    "ORIN_HARDWARE_PROFILES",
    "benchmark_gated_deltanet_prefill",
    "PagedNSAAttention",
    "PagedNSAKVInt4Attention",
    "HadamardINT4PagedKVCachePool",
    "benchmark_int4_paged_nsa_attention",
    "benchmark_nsa_block_sparse_attention",
    "evaluate_otplan_perplexity_and_roofline",
    "cuda_gdn_wy_stats",
    "cuda_gdn_wy_reset_stats",
    "cuda_gdn_wy_set_policy",
    "cuda_nsa_int4_stats",
    "cuda_nsa_int4_reset_stats",
    "cuda_nsa_stats",
    "cuda_nsa_reset_stats",
    "cuda_nsa_set_policy",
    "VisionLinearTC",
    "SUPPORTED_VISION_QUANT_MODES",
    "benchmark_vision_encoders_quant_tc",
    "cuda_vision_tc_stats",
    "cuda_vision_tc_reset_stats",
    "cuda_vision_tc_set_policy",
    "OrinUmaMonitor",
    "classify_uma_pressure",
    "collect_operator_hotspots",
    "evaluate_orin_acceptance_gates",
    "export_perfetto_trace_json",
    "is_operator_profiler_enabled",
    "probe_jetpack6_environment",
    "profile_multimodal_e2e_chain",
    "reset_operator_profiler",
    "reset_uma_peak",
    "sample_uma_watermark",
    "set_operator_profiler",
    "load_cuda_backend",
    "unload_cuda_backend",
]
