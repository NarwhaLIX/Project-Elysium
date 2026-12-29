#include "basalt/models/builtin.hpp"

#include "basalt/model/adapter.hpp"

#include <memory>

// One BASALT_BUILT_MODEL(<arch>) line per model in BASALT_MODELS, written by cmake/models.cmake. Each model's adapter
// factory is basalt::models::<arch>::make_adapter(), declared here so the model's headers stay out of this file.
namespace basalt::models {
#define BASALT_BUILT_MODEL(arch) \
    namespace arch { std::unique_ptr<model::ModelAdapter> make_adapter(); }
#include "builtin_models.inc"
#undef BASALT_BUILT_MODEL

#if defined(BASALT_MODEL_QWEN35) || defined(BASALT_MODEL_QWEN35MOE)
namespace qwen35 { void register_safetensors_provider(); }
#endif
#ifdef BASALT_MODEL_MUSEGLIMMER
namespace museglimmer { void register_safetensors_provider(); }
#endif
#ifdef BASALT_MODEL_INKLING2
namespace inkling2 { void register_safetensors_provider(); }
#endif
#ifdef BASALT_MODEL_GEMMA4
namespace gemma4 { void register_safetensors_provider(); }
#endif
#ifdef BASALT_MODEL_DEEPSEEK41
namespace deepseek41 { void register_safetensors_provider(); }
#endif
#ifdef BASALT_MODEL_QWEN4EXP
namespace qwen4exp { void register_safetensors_provider(); }
#endif

void register_builtin_models() {
    register_model_table();
#define BASALT_BUILT_MODEL(arch) \
    if (model::find_adapter(#arch) == nullptr) model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef BASALT_BUILT_MODEL
#if defined(BASALT_MODEL_QWEN35) || defined(BASALT_MODEL_QWEN35MOE)
    qwen35::register_safetensors_provider();
#endif
#ifdef BASALT_MODEL_MUSEGLIMMER
    museglimmer::register_safetensors_provider();
#endif
#ifdef BASALT_MODEL_INKLING2
    inkling2::register_safetensors_provider();
#endif
#ifdef BASALT_MODEL_GEMMA4
    gemma4::register_safetensors_provider();
#endif
#ifdef BASALT_MODEL_DEEPSEEK41
    deepseek41::register_safetensors_provider();
#endif
#ifdef BASALT_MODEL_QWEN4EXP
    qwen4exp::register_safetensors_provider();
#endif
}

}  // namespace basalt::models
