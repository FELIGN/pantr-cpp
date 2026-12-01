# ctest driver: install pantr's build tree to a fresh prefix, then build and run the consumer
# project against that prefix alone.
#
# Inputs: BUILD_DIR, WORK_DIR, CONSUMER_SOURCE, CXX_COMPILER, GENERATOR, MAKE_PROGRAM, MT_PROGRAM
# (the MSVC manifest tool, else empty), BUILD_TYPE,
# COMPONENTS ("mpi" when pantr::mpi was built, "metis" when pantr::metis was, separated by "|").
cmake_minimum_required(VERSION 3.28)

string(REPLACE "|" ";" COMPONENTS "${COMPONENTS}")

set(prefix "${WORK_DIR}/prefix")
# The prefix and the consumer build are this test's own output, recreated on every run so a stale
# install can never satisfy it.
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

function(run_step name)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${name} failed (exit ${rc}):\n${out}${err}")
  endif()
  message(STATUS "[${name}] ok")
  set(last_output "${out}" PARENT_SCOPE)
endfunction()

run_step(install "${CMAKE_COMMAND}" --install "${BUILD_DIR}" --prefix "${prefix}")

# The native-ISA flag is the consumer's decision: the exported targets must not carry one.
file(GLOB targets_file "${prefix}/*/cmake/pantr/pantrTargets.cmake")
if(NOT targets_file)
  message(FATAL_ERROR "no pantrTargets.cmake under ${prefix}")
endif()
file(READ "${targets_file}" exported)
if(exported MATCHES "-m(arch|cpu)=")
  message(FATAL_ERROR "the installed pantrTargets.cmake carries an ISA flag")
endif()

# Core: find_package(pantr) with every search location except the fresh prefix switched off.
set(isolate
    -DCMAKE_FIND_USE_CMAKE_SYSTEM_PATH=OFF -DCMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH=OFF
    -DCMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH=OFF -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
    -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_INSTALL_PREFIX=OFF
    # Nor a pantr_ROOT variable or environment variable of the caller's.
    -DCMAKE_FIND_USE_PACKAGE_ROOT_PATH=OFF)
set(common -G "${GENERATOR}" -DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}
           -DCMAKE_CXX_COMPILER=${CXX_COMPILER} -DCMAKE_BUILD_TYPE=${BUILD_TYPE}
           -DCMAKE_PREFIX_PATH=${prefix} -DPANTR_EXPECTED_PREFIX=${prefix})
# MSVC links through the manifest tool, which CMake finds on the PATH: the isolation above switches
# that search off, so the outer build's tool is passed in.
if(MT_PROGRAM)
  list(APPEND common -DCMAKE_MT=${MT_PROGRAM})
endif()

# The core consumer leaves PANTR_NATIVE_ARCH at its default (ON: built and run on this machine);
# the mpi consumer turns it OFF. Each asserts the flag follows its own setting.
run_step(configure-core "${CMAKE_COMMAND}" -S "${CONSUMER_SOURCE}" -B "${WORK_DIR}/core" ${common}
         ${isolate})
run_step(build-core "${CMAKE_COMMAND}" --build "${WORK_DIR}/core")
run_step(run-core "${WORK_DIR}/core/pantr_consumer")
message(STATUS "consumer output: ${last_output}")

# The same consumer with PANTR_NATIVE_ARCH=OFF: configuring asserts the flag is absent.
run_step(configure-core-off "${CMAKE_COMMAND}" -S "${CONSUMER_SOURCE}" -B "${WORK_DIR}/core-off"
         ${common} ${isolate} -DPANTR_NATIVE_ARCH=OFF)

# Component mpi-capsule alone loads the capsule target and nothing else.
run_step(configure-capsule "${CMAKE_COMMAND}" -S "${CONSUMER_SOURCE}" -B "${WORK_DIR}/capsule"
         ${common} ${isolate} -DCONSUMER_CAPSULE_ONLY=ON)

# Component mpi: MPI itself is found where the system keeps it, so only pantr is isolated (the
# consumer asserts pantr_DIR is under the prefix).
if("mpi" IN_LIST COMPONENTS)
  run_step(configure-mpi "${CMAKE_COMMAND}" -S "${CONSUMER_SOURCE}" -B "${WORK_DIR}/mpi" ${common}
           -DCONSUMER_WITH_MPI=ON -DPANTR_NATIVE_ARCH=OFF -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
           -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF)
  run_step(build-mpi "${CMAKE_COMMAND}" --build "${WORK_DIR}/mpi")
endif()

# Component metis: METIS itself is found where the system keeps it, as MPI is above. Without the
# provider in the prefix, the request must fail at configure time with the package's own message.
set(metis_args ${common} -DCONSUMER_WITH_METIS=ON -DPANTR_NATIVE_ARCH=OFF
               -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF)
if("metis" IN_LIST COMPONENTS)
  run_step(configure-metis "${CMAKE_COMMAND}" -S "${CONSUMER_SOURCE}" -B "${WORK_DIR}/metis"
           ${metis_args})
  # The metis target alone: pantr_consumer is built and run above, and metis mode changes nothing
  # in it.
  run_step(build-metis "${CMAKE_COMMAND}" --build "${WORK_DIR}/metis"
           --target pantr_consumer_metis)
  run_step(run-metis "${WORK_DIR}/metis/pantr_consumer_metis")
  message(STATUS "metis consumer output: ${last_output}")
else()
  execute_process(COMMAND "${CMAKE_COMMAND}" -S "${CONSUMER_SOURCE}" -B "${WORK_DIR}/metis-absent"
                          ${metis_args}
                  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  string(REGEX REPLACE "[ \t\r\n]+" " " err_flat "${err}")
  if(rc EQUAL 0 OR NOT err_flat MATCHES
                   "pantr was installed without METIS, so component metis is absent")
    message(FATAL_ERROR "COMPONENTS metis from a prefix installed without METIS must fail with the "
                        "package's message (exit ${rc}):\n${out}${err}")
  endif()
  message(STATUS "[configure-metis-absent] refused, as it must be")
endif()

# Component development alone, as the Python wheel installs it: pantr's headers and its package,
# no bundled third-party headers. COMPONENTS mpi-capsule is found there (what the pantr-mpi sdist
# asks for), and pantr::pantr is refused with the package's own message.
set(dev_prefix "${WORK_DIR}/development")
run_step(install-development "${CMAKE_COMMAND}" --install "${BUILD_DIR}" --prefix "${dev_prefix}"
         --component development)
file(GLOB_RECURSE dev_third_party RELATIVE "${dev_prefix}" "${dev_prefix}/*")
list(FILTER dev_third_party INCLUDE REGEX "third_party/|THIRD_PARTY_NOTICES")
if(dev_third_party)
  message(FATAL_ERROR "component development installed third-party files: ${dev_third_party}")
endif()
set(common_dev -G "${GENERATOR}" -DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}
               -DCMAKE_CXX_COMPILER=${CXX_COMPILER} -DCMAKE_BUILD_TYPE=${BUILD_TYPE}
               -DCMAKE_PREFIX_PATH=${dev_prefix})
if(MT_PROGRAM)
  list(APPEND common_dev -DCMAKE_MT=${MT_PROGRAM})
endif()
run_step(configure-development-capsule "${CMAKE_COMMAND}" -S "${CONSUMER_SOURCE}"
         -B "${WORK_DIR}/development-capsule" ${common_dev} ${isolate} -DCONSUMER_CAPSULE_ONLY=ON)
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${CONSUMER_SOURCE}" -B "${WORK_DIR}/development-core"
                        ${common_dev} ${isolate}
                RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(rc EQUAL 0 OR NOT err MATCHES "provides COMPONENTS[ \t\r\n]+mpi-capsule[ \t\r\n]+only")
  message(FATAL_ERROR "pantr::pantr from component development alone must be refused by the "
                      "package (exit ${rc}):\n${out}${err}")
endif()
message(STATUS "[configure-development-core] refused, as it must be")
