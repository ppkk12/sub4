cmake_minimum_required(VERSION 3.24)
project(sub4 VERSION 1.0.0 LANGUAGES C CXX)

if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Sub4 targets Windows x64 only")
endif()

option(SUB4_WITH_VULKAN "Build the Vulkan parts (fetches Vulkan-Headers and glslang from GitHub)" ON)
option(SUB4_BUILD_TESTS "Build tests" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Static CRT: the client is a single exe with no VC++ redistributable.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(SUB4_WARN /W4 /permissive- /utf-8 /EHsc /arch:AVX2 /Zc:__cplusplus /wd4324)
add_compile_definitions(UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)

# ------------------------------------------------------------------ third party (GitHub)
if(SUB4_WITH_VULKAN)
  include(FetchContent)
  set(FETCHCONTENT_QUIET OFF)
  FetchContent_Declare(vulkan_headers
    GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
    GIT_TAG        v1.4.304
    GIT_SHALLOW    TRUE)
  FetchContent_Declare(glslang
    GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git
    GIT_TAG        15.1.0
    GIT_SHALLOW    TRUE)
  set(ENABLE_OPT OFF CACHE BOOL "" FORCE)            # no SPIRV-Tools dependency
  set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
  set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
  set(ENABLE_GLSLANG_BINARIES ON CACHE BOOL "" FORCE)
  set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
  set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  set(BUILD_EXTERNAL OFF CACHE BOOL "" FORCE)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(vulkan_headers glslang)

  # Compiles a GLSL compute shader to SPIR-V and emits a C header with `const uint32_t <sym>[]`.
  set(SUB4_SHADER_OUT ${CMAKE_CURRENT_BINARY_DIR}/shaders)
  file(MAKE_DIRECTORY ${SUB4_SHADER_OUT})
  function(sub4_shader target src sym)
    set(out ${SUB4_SHADER_OUT}/${sym}.h)
    add_custom_command(OUTPUT ${out}
      COMMAND $<TARGET_FILE:glslang-standalone> -V --target-env vulkan1.3 --vn ${sym} -o ${out} ${src}
      DEPENDS ${src} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fwd/common.glsl glslang-standalone
      COMMENT "glslang ${sym}"
      VERBATIM)
    target_sources(${target} PRIVATE ${out})
    target_include_directories(${target} PRIVATE ${SUB4_SHADER_OUT})
  endfunction()
endif()

# ------------------------------------------------------------------ core library
add_library(sub4_core STATIC
  src/format/sub4_format.cpp
  src/format/sub4_reader.cpp
  src/io/direct_io.cpp
  src/io/expert_cache.cpp
  src/io/hub.cpp
  src/cpu/cpu_kernels.cpp
  src/util/json.cpp
  src/util/thread_pool.cpp
  src/io/job_limits.cpp
  src/text/tokenizer.cpp
  src/text/tool_calls.cpp
  src/text/chat_format.cpp)
target_include_directories(sub4_core PUBLIC include src)
target_compile_options(sub4_core PRIVATE ${SUB4_WARN})
target_link_libraries(sub4_core PUBLIC psapi ws2_32 winhttp bcrypt)

if(SUB4_WITH_VULKAN)
  target_sources(sub4_core PRIVATE src/vk/vk_loader.cpp src/vk/vk_context.cpp src/vk/gpu_ops.cpp src/vk/vram_pool.cpp
    src/model/model_config.cpp src/model/split_moe.cpp src/model/engine.cpp
    src/model/chat_session.cpp src/server/server.cpp)
  foreach(s gemm norm elem conv gdn gdn_replay kvstore idxkey qsa_select attn ple_gate hadamard)
    sub4_shader(sub4_core ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fwd/${s}.comp spv_${s})
  endforeach()
  # The chat page of `sub4 serve` is part of the exe.
  add_custom_command(OUTPUT ${SUB4_SHADER_OUT}/web_index.h
    COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_CURRENT_SOURCE_DIR}/web/index.html -DOUT=${SUB4_SHADER_OUT}/web_index.h -DSYM=web_index -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed.cmake
    DEPENDS web/index.html cmake/embed.cmake VERBATIM)
  target_sources(sub4_core PRIVATE ${SUB4_SHADER_OUT}/web_index.h)
  target_link_libraries(sub4_core PUBLIC Vulkan::Headers)
  target_compile_definitions(sub4_core PUBLIC VK_NO_PROTOTYPES SUB4_WITH_VULKAN=1)
endif()

# ------------------------------------------------------------------ CLI
add_executable(sub4 src/main.cpp src/sub4.manifest)  # manifest: UTF-8 command line
target_link_libraries(sub4 PRIVATE sub4_core)
target_compile_options(sub4 PRIVATE ${SUB4_WARN})
target_compile_definitions(sub4 PRIVATE SUB4_RELEASE="${PROJECT_VERSION}")

# ------------------------------------------------------------------ tests
if(SUB4_BUILD_TESTS)
  enable_testing()
  find_package(Python3 COMPONENTS Interpreter)

  add_executable(test_direct_io tests/test_direct_io.cpp)
  target_link_libraries(test_direct_io PRIVATE sub4_core)
  target_compile_options(test_direct_io PRIVATE ${SUB4_WARN})
  add_test(NAME direct_io_ple_bench COMMAND test_direct_io --size-mib 1024 --lookups 100000)
  set_tests_properties(direct_io_ple_bench PROPERTIES TIMEOUT 900)

  if(Python3_FOUND AND SUB4_WITH_VULKAN)
    add_test(NAME hub_download COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_hub.py $<TARGET_FILE:sub4> ${CMAKE_CURRENT_BINARY_DIR}/hub_test)
    set_tests_properties(hub_download PROPERTIES TIMEOUT 300)
  endif()

  if(Python3_FOUND)
    set(SUB4_FIXTURES ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
    add_test(NAME make_python_fixtures
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../packer/make_engine_fixtures.py ${SUB4_FIXTURES})
    set_tests_properties(make_python_fixtures PROPERTIES FIXTURES_SETUP py_fixtures)

    add_executable(test_sub4_reader tests/test_sub4_reader.cpp)
    target_link_libraries(test_sub4_reader PRIVATE sub4_core)
    target_compile_options(test_sub4_reader PRIVATE ${SUB4_WARN})
    add_test(NAME sub4_reader_python_roundtrip COMMAND test_sub4_reader ${SUB4_FIXTURES}/tiny.sub4)
    set_tests_properties(sub4_reader_python_roundtrip PROPERTIES FIXTURES_REQUIRED py_fixtures)
  endif()

  if(SUB4_WITH_VULKAN)
    add_executable(test_fused_iq2_gemv tests/test_fused_iq2_gemv.cpp)
    target_link_libraries(test_fused_iq2_gemv PRIVATE sub4_core)
    target_compile_options(test_fused_iq2_gemv PRIVATE ${SUB4_WARN})
    sub4_shader(test_fused_iq2_gemv ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fused_iq2_gemv.comp spv_fused_iq2_gemv)
    sub4_shader(test_fused_iq2_gemv ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemv_f32.comp spv_gemv_f32)
    add_test(NAME fused_iq2_gemv COMMAND test_fused_iq2_gemv)
    set_tests_properties(fused_iq2_gemv PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    if(Python3_FOUND)
      add_test(NAME fused_iq2_gemv_python_fixture
        COMMAND test_fused_iq2_gemv --fixture ${SUB4_FIXTURES}/iq2p_gemv.bin)
      set_tests_properties(fused_iq2_gemv_python_fixture PROPERTIES
        FIXTURES_REQUIRED py_fixtures SKIP_RETURN_CODE 77)
    endif()
  endif()
endif()

# ------------------------------------------------------------------ engine vs. PyTorch
# Fixtures need torch + transformers >= 5.27.1: point SUB4_REF_PYTHON at such an interpreter, e.g. a venv made by
# packer/setup_ref_env.ps1. Without one the logit tests are reported as skipped, never as passed.
if(SUB4_BUILD_TESTS AND SUB4_WITH_VULKAN AND Python3_FOUND)
  add_executable(test_kernels tests/test_kernels.cpp)
  add_executable(test_engine_logits tests/test_engine_logits.cpp)
  foreach(t test_kernels test_engine_logits)
    target_link_libraries(${t} PRIVATE sub4_core)
    target_compile_options(${t} PRIVATE ${SUB4_WARN})
  endforeach()
  add_test(NAME kernels_all_qtypes COMMAND test_kernels ${SUB4_FIXTURES}/kernels.bin ${SUB4_FIXTURES}/kvq4.bin)
  set_tests_properties(kernels_all_qtypes PROPERTIES FIXTURES_REQUIRED py_fixtures TIMEOUT 600)

  find_program(SUB4_REF_PYTHON NAMES python PATHS ${CMAKE_CURRENT_BINARY_DIR}/refenv/Scripts NO_DEFAULT_PATH
               DOC "Python with torch and transformers >= 5.27.1")
  set(ref_py ${SUB4_REF_PYTHON})
  if(NOT ref_py)
    set(ref_py ${Python3_EXECUTABLE})
  endif()
  set(SUB4_E2E ${CMAKE_CURRENT_BINARY_DIR}/e2e)
  # Tokenizer and chat template against Hugging Face. Needs the model's tokenizer.json and chat_template.jinja.
  set(SUB4_TOKENIZER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../models CACHE PATH "folder with tokenizer.json and chat_template.jinja")
  add_executable(test_tokenizer tests/test_tokenizer.cpp)
  target_link_libraries(test_tokenizer PRIVATE sub4_core)
  target_compile_options(test_tokenizer PRIVATE ${SUB4_WARN})
  add_test(NAME make_tokenizer_refs COMMAND ${ref_py} ${CMAKE_CURRENT_SOURCE_DIR}/../packer/make_tokenizer_refs.py
           ${SUB4_TOKENIZER_DIR} ${CMAKE_CURRENT_BINARY_DIR}/tokenizer_refs.bin)
  set_tests_properties(make_tokenizer_refs PROPERTIES FIXTURES_SETUP tok_refs SKIP_RETURN_CODE 77)
  add_test(NAME tokenizer_vs_hf COMMAND test_tokenizer ${SUB4_TOKENIZER_DIR}/tokenizer.json ${CMAKE_CURRENT_BINARY_DIR}/tokenizer_refs.bin)
  set_tests_properties(tokenizer_vs_hf PROPERTIES FIXTURES_REQUIRED tok_refs SKIP_RETURN_CODE 77)
  add_test(NAME make_engine_refs COMMAND ${ref_py} ${CMAKE_CURRENT_SOURCE_DIR}/../packer/make_engine_refs.py ${SUB4_E2E})
  set_tests_properties(make_engine_refs PROPERTIES FIXTURES_SETUP engine_refs SKIP_RETURN_CODE 77 TIMEOUT 1800)
  function(sub4_logits name)
    add_test(NAME ${name} COMMAND test_engine_logits ${ARGN})
    set_tests_properties(${name} PROPERTIES FIXTURES_REQUIRED engine_refs SKIP_RETURN_CODE 77 TIMEOUT 1800)
  endfunction()
  # Strict: FP32 KV cache and float CPU kernels, so the whole forward pass is continuous and must agree to float rounding.
  sub4_logits(logits_f32_vs_original ${SUB4_E2E}/tiny_f32.sub4 ${SUB4_E2E}/tiny_f32.bin --kv f32 --tol 1e-4 --cpu-float)
  foreach(m tiny_mix tiny_iq2 tiny_v2 wide_mix)
    sub4_logits(logits_${m} ${SUB4_E2E}/${m}.sub4 ${SUB4_E2E}/${m}.bin --kv f32 --tol 1e-4 --cpu-float)
    # Q4_0 KV (production setting): a key or value that sits 1e-6 from a rounding boundary may flip by one code, which
    # moves logits by up to ~1e-2. Checked for tiny_iq2 and wide_mix: one flipped code explains the whole difference
    # (1.1e-2 -> 2e-5 and 6.7e-3 -> 5e-4). The quantizer itself is checked bit for bit in kernels_all_qtypes.
    sub4_logits(logits_${m}_kvq4 ${SUB4_E2E}/${m}.sub4 ${SUB4_E2E}/${m}_kvq4.bin --kv q4 --tol 2e-2)
  endforeach()
  sub4_logits(logits_direct_weights ${SUB4_E2E}/wide_mix.sub4 ${SUB4_E2E}/wide_mix.bin --kv f32 --tol 1e-4 --cpu-float --direct)
  sub4_logits(logits_long_context ${SUB4_E2E}/tiny_mix.sub4 ${SUB4_E2E}/tiny_long.bin --kv f32 --tol 1e-4 --cpu-float --ctx 4096 --batch 32)
  sub4_logits(logits_top_p ${SUB4_E2E}/tiny_mix.sub4 ${SUB4_E2E}/tiny_top_p.bin --kv f32 --tol 1e-4 --cpu-float --top-p 0.7 --min-experts 2)
  # Production CPU kernels round x to int16 (--cpu-float above turns that off): errors grow from 1e-5 to a few 1e-4.
  # No long-context case here: a group selection whose margin is below that error may flip and move one position a lot.
  foreach(m tiny_mix tiny_v2 wide_mix)
    sub4_logits(logits_${m}_int16 ${SUB4_E2E}/${m}.sub4 ${SUB4_E2E}/${m}.bin --kv f32 --tol 1e-3)
  endforeach()
  # Tiny VRAM / RAM budgets with LFU slots replaced on every layer: DMA into slots the GPU has just used, evictions, Direct I/O misses, several CPU rounds per layer.
  sub4_logits(split_moe_tight_budgets ${SUB4_E2E}/tiny_mix.sub4 ${SUB4_E2E}/tiny_mix.bin --kv f32 --tol 1e-4 --cpu-float
              --pinned 2 --vram-experts-kib 700 --ram-kib 2500 --churn --need-all-paths)
  # Which experts are cached, and when reads finish, must not change a single bit (CPU experts, int16 kernels).
  sub4_logits(moe_repro_big_cache ${SUB4_E2E}/tiny_mix.sub4 ${SUB4_E2E}/tiny_mix.bin --kv f32 --tol 1e-3
              --vram-experts-kib 0 --dump ${SUB4_E2E}/repro_a.raw)
  sub4_logits(moe_repro_small_cache ${SUB4_E2E}/tiny_mix.sub4 ${SUB4_E2E}/tiny_mix.bin --kv f32 --tol 1e-3
              --vram-experts-kib 0 --ram-kib 700 --dump ${SUB4_E2E}/repro_b.raw)
  sub4_logits(moe_repro_resized_cache ${SUB4_E2E}/tiny_mix.sub4 ${SUB4_E2E}/tiny_mix.bin --kv f32 --tol 1e-3
              --vram-experts-kib 0 --resize-kib 700 --dump ${SUB4_E2E}/repro_c.raw)
  add_test(NAME moe_repro_resized_bitwise COMMAND ${CMAKE_COMMAND} -E compare_files ${SUB4_E2E}/repro_a.raw ${SUB4_E2E}/repro_c.raw)
  set_tests_properties(moe_repro_resized_bitwise PROPERTIES DEPENDS "moe_repro_big_cache;moe_repro_resized_cache" SKIP_RETURN_CODE 2)
  add_test(NAME moe_repro_bitwise COMMAND ${CMAKE_COMMAND} -E compare_files ${SUB4_E2E}/repro_a.raw ${SUB4_E2E}/repro_b.raw)
  set_tests_properties(moe_repro_bitwise PROPERTIES DEPENDS "moe_repro_big_cache;moe_repro_small_cache" SKIP_RETURN_CODE 2)  # 2: no files, references were skipped
  # Negative control: another model's weights must be rejected.
  sub4_logits(logits_negative_control ${SUB4_E2E}/tiny_mix.sub4 ${SUB4_E2E}/tiny_iq2.bin --kv f32 --tol 1e-4 --cpu-float)
  set_tests_properties(logits_negative_control PROPERTIES WILL_FAIL TRUE SKIP_RETURN_CODE "")
endif()
