#ifndef ORINFLOW_PUBLIC_SDK_ORINFLOW_HPP
#define ORINFLOW_PUBLIC_SDK_ORINFLOW_HPP

#if __cplusplus < 202002L
#error "OrinFlow C++ SDK requires C++20 or newer (-std=c++20)"
#endif

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>
#include "orinflow.h"
#if defined(__has_include) && __has_include("../c_runtime/otplan_cpp.hpp")
#include "../c_runtime/otplan_cpp.hpp"
#include "../c_runtime/otplan_tokenizer.hpp"
#include "../c_runtime/otplan_json_grammar.hpp"
#include "../c_runtime/otplan_llm.hpp"
#include "../c_runtime/otplan_paged_engine.hpp"
#include "../c_runtime/otplan_qwen_hybrid_mtp.hpp"
#include "../c_runtime/otplan_vlm.hpp"
#include "../c_runtime/otplan_qwen_vl_hybrid_mtp.hpp"
#include "../c_runtime/otplan_dinov3_sam2.hpp"
#include "../c_runtime/otplan_model_pool.hpp"
#include "../c_runtime/otplan_trt_bridge.hpp"
#include "../c_runtime/otplan_orin_profiler.hpp"
#else
#include "../../c_runtime/otplan_cpp.hpp"
#include "../../c_runtime/otplan_tokenizer.hpp"
#include "../../c_runtime/otplan_json_grammar.hpp"
#include "../../c_runtime/otplan_llm.hpp"
#include "../../c_runtime/otplan_paged_engine.hpp"
#include "../../c_runtime/otplan_qwen_hybrid_mtp.hpp"
#include "../../c_runtime/otplan_vlm.hpp"
#include "../../c_runtime/otplan_qwen_vl_hybrid_mtp.hpp"
#include "../../c_runtime/otplan_dinov3_sam2.hpp"
#include "../../c_runtime/otplan_model_pool.hpp"
#include "../../c_runtime/otplan_trt_bridge.hpp"
#include "../../c_runtime/otplan_orin_profiler.hpp"
#endif

namespace orinflow {

template <typename T>
concept TrivialTensorElement = ot::ContiguousTensorElement<T>;

inline std::string framework_name() { return ORINFLOW_NAME; }
inline std::string version_string() { return ORINFLOW_VERSION_STR; }
inline constexpr int abi_version() noexcept { return ORINFLOW_ABI_VERSION; }
inline constexpr int cpp_standard() noexcept { return 20; }

inline constexpr bool is_power_of_two(size_t n) noexcept {
    return std::has_single_bit(n);
}

inline constexpr size_t next_power_of_two(size_t n) noexcept {
    return n == 0 ? 1 : std::bit_ceil(n);
}

inline constexpr int log2_exact(size_t n) noexcept {
    return std::has_single_bit(n) ? std::countr_zero(n) : -1;
}

inline constexpr uint32_t fp32_to_bits(float v) noexcept {
    return std::bit_cast<uint32_t>(v);
}

inline constexpr float bits_to_fp32(uint32_t bits) noexcept {
    return std::bit_cast<float>(bits);
}

template <TrivialTensorElement T>
inline std::span<const uint8_t> as_byte_span(std::span<const T> elems) noexcept {
    return std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(elems.data()),
        elems.size_bytes()
    );
}

template <TrivialTensorElement T>
inline std::span<uint8_t> as_writable_byte_span(std::span<T> elems) noexcept {
    return std::span<uint8_t>(
        reinterpret_cast<uint8_t*>(elems.data()),
        elems.size_bytes()
    );
}

using TensorInfo = ot::TensorInfo;
using DynamicOutput = ot::DynamicOutput;
using GdnWyTelemetryStats = ot::GdnWyTelemetryStats;
using NsaTelemetryStats = ot::NsaTelemetryStats;
using NsaInt4TelemetryStats = ot::NsaInt4TelemetryStats;
using VisionTcTelemetryStats = ot::VisionTcTelemetryStats;
using SessionOptions = ot::SessionOptions;
using Session = ot::Session;
using LoraAdapter = ot::LoraAdapter;
using BPETokenizer = ot::BPETokenizer;
using SamplingParams = ot::SamplingParams;
using LLMSampler = ot::LLMSampler;
using PagedKVPool = ot::PagedKVPool;
using RadixPagedKVManager = ot::RadixPagedKVManager;
using ContinuousBatchServerEngine = ot::ContinuousBatchServerEngine;
using QwenHybridMTPConfig = ot::QwenHybridMTPConfig;
using QwenHybridMTPStats = ot::QwenHybridMTPStats;
using QwenHybridMTPEngine = ot::QwenHybridMTPEngine;
using JsonConstraint = ot::JsonConstraint;
using PrefixKVCache = ot::PrefixKVCache;
using ChatMessage = ot::ChatMessage;
using ChatTemplateKind = ot::ChatTemplateKind;
using GenerationStats = ot::GenerationStats;
using StreamingChatEngine = ot::StreamingChatEngine;
using MultimodalEngine = ot::MultimodalEngine;
using QwenVLConfig = ot::QwenVLConfig;
using QwenVLMediaInput = ot::QwenVLMediaInput;
using QwenVLStats = ot::QwenVLStats;
using QwenVLEngine = ot::QwenVLEngine;
using QwenVLHybridMTPConfig = ot::QwenVLHybridMTPConfig;
using QwenVLHybridMTPStreamToken = ot::QwenVLHybridMTPStreamToken;
using QwenVLHybridMTPStats = ot::QwenVLHybridMTPStats;
using QwenVLHybridMTPEngine = ot::QwenVLHybridMTPEngine;
using TrtEngineSession = ot::TrtEngineSession;
using DinoV3Config = ot::DinoV3Config;
using DinoV3Features = ot::DinoV3Features;
using DinoV3Engine = ot::DinoV3Engine;
using Sam2PointPrompt = ot::Sam2PointPrompt;
using Sam2BoxPrompt = ot::Sam2BoxPrompt;
using Sam2FrameResult = ot::Sam2FrameResult;
using Sam2VideoEngine = ot::Sam2VideoEngine;
using WorkloadKind = ot::WorkloadKind;
using WorkloadResidency = ot::WorkloadResidency;
using EvictionMode = ot::EvictionMode;
using QwenVLBundle = ot::QwenVLBundle;
using ModelPoolConfig = ot::ModelPoolConfig;
using WorkloadStatus = ot::WorkloadStatus;
using PoolSnapshot = ot::PoolSnapshot;
using ModelPool = ot::ModelPool;
using UmaPressureLevel = ot::UmaPressureLevel;
using UmaWatermarkSnapshot = ot::UmaWatermarkSnapshot;
using UmaTimelinePoint = ot::UmaTimelinePoint;
using UmaWatermarkMonitor = ot::UmaWatermarkMonitor;
using OpHotspotEntry = ot::OpHotspotEntry;
using ProfileStageSpan = ot::ProfileStageSpan;
using MultimodalChainProfiler = ot::MultimodalChainProfiler;
template <typename T>
using ExclusiveLease = ot::ExclusiveLease<T>;
template <typename T>
using SharedLease = ot::SharedLease<T>;

}

#endif
