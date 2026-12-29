// src/models/deepseek41/safetensors_load.hpp - GPU dense upload, MXFP4 expert source, & split-plane Engram wiring.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/ram_table.hpp"
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "models/deepseek41/model.hpp"

#include <array>
#include <map>
#include <memory>
#include <string>

namespace basalt::models::deepseek41 {

bool load_st_deepseek41(const DsModel& m, const Pack& pack, core::LoadPlan& plan, bool ple_ram,
                        std::map<std::string, DevTensor>& dev,
                        std::array<std::unique_ptr<core::SafetensorsExpertSource>, 2>& st_exp,
                        core::RamTable& engram_codes_ram, core::RamTable& engram_scales_ram,
                        std::unique_ptr<ngram::PleReader>& engram, std::string& err);

bool attach_st_engram_ram(const Pack& pack, core::RamTable& engram_codes_ram, core::RamTable& engram_scales_ram,
                          ngram::PleReader& engram, std::string& err);

}  // namespace basalt::models::deepseek41
