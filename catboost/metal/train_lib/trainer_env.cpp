#include <catboost/libs/train_lib/trainer_env.h>
#include <catboost/metal/native/metal_trainer.h>
#include <catboost/libs/helpers/exception.h>
#include <catboost/libs/logging/logging.h>

namespace NCB {
namespace {
    class TMetalTrainerEnv final : public ITrainerEnv {
    public:
        explicit TMetalTrainerEnv(const NCatboostOptions::TCatBoostOptions& options) {
            const auto& system = options.SystemOptions.Get();
            CB_ENSURE(system.Devices == "-1" || system.Devices == "0",
                      "Metal currently supports the default Apple GPU only (devices='0')");
            if (system.GpuRamPart.IsSet() || system.PinnedMemorySize.IsSet()) {
                // CUDA memory tuning: accepted so that CUDA configurations run unchanged.
                CATBOOST_WARNING_LOG << "Metal uses unified memory; gpu_ram_part and pinned_memory_size are ignored" << Endl;
            }
            char name[256] = {};
            char error[2048] = {};
            CB_ENSURE(cbm_device_info(name, sizeof(name), error, sizeof(error)) == 0,
                      "Cannot initialize the Metal GPU backend: " << error);
        }
    };

    TTrainerEnvFactory::TRegistrator<TMetalTrainerEnv> MetalTrainerEnvRegistrator(ETaskType::GPU);
}
}
