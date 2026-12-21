# The C++ test suite. It owns what the Python suite cannot observe: the C++ API's validation and
# exception types, the pool's concurrency semantics, lazy blocks under TSan, the installed
# package, and the header rules (no mpi.h in the core, no fast-math).
include("${pantr_doctest_SOURCE_DIR}/scripts/cmake/doctest.cmake")

# Every test is stopped after this many seconds, so a hang fails its test rather than running on
# to the CI job's limit, ctest setting no timeout of its own here. A heuristic, not a derived
# bound: several times the longest test of a CI run on the slowest legs (the sanitizers and MSVC),
# and well below the jobs' limit. A doctest case takes it whole, so a slower machine raises it here;
# an add_test that needs longer sets its own TIMEOUT, which the loop at the end of this file keeps.
set(PANTR_TEST_TIMEOUT 600 CACHE STRING "Seconds after which ctest stops a C++ test")

set(_pantr_test_sources
    test_main.cpp
    test_config.cpp
    test_errors.cpp
    test_format.cpp
    test_ndarray.cpp
    test_mdspan.cpp
    test_lazy.cpp
    test_simd.cpp
    test_exact_rational.cpp
    test_affinity.cpp
    test_work_model.cpp
    test_parallel.cpp
    test_dependencies.cpp
    test_quad.cpp
    test_basis.cpp
    test_change_basis.cpp
    test_binomial.cpp
    test_bezier_eval.cpp
    test_bezier_ops.cpp
    test_bezier_subdivide.cpp
    test_bezier_reduce.cpp
    test_bezier_fit.cpp
    test_geometry.cpp
    test_transform.cpp
    test_grid_index_bvh.cpp
    test_grid_tags.cpp
    test_grid_tensor_product.cpp
    test_grid_hierarchical.cpp
    test_grid_partition.cpp
    test_partition_graph.cpp
    test_grid_overlay_quadrature.cpp
    test_bspline_knots.cpp
    test_bspline_basis_1d.cpp
    test_bspline_space.cpp
    test_bspline_space_nd.cpp
    test_bspline.cpp
    test_bspline_knot_insertion.cpp
    test_bspline_periodic_projection.cpp
    test_bspline_knot_removal.cpp
    test_bspline_degree.cpp
    test_bspline_degree_reduction.cpp
    test_bspline_degree_random.cpp
    test_bspline_derivative.cpp
    test_bspline_slice.cpp
    test_bspline_reparametrize.cpp
    test_bspline_mode_product.cpp
    test_bspline_extraction.cpp
    test_bspline_to_beziers.cpp
    test_bspline_product.cpp
    test_bspline_fit.cpp
    test_bspline_locate.cpp
    test_thb_space.cpp
    test_thb_refine.cpp
    test_local_space.cpp
    test_build_local.cpp
    test_mpi_distributed.cpp
    test_thb_spline.cpp
    test_thb_extraction.cpp
    test_thb_qi.cpp
    test_multipatch.cpp
    test_cad_primitives.cpp
    test_cad_compat.cpp
    test_cad_operations.cpp
    test_cad_coons.cpp
    test_cad_join.cpp
    test_linalg_dense.cpp
    test_kron_apply.cpp
    test_spanwise_extraction.cpp
    test_spanwise_extraction_batch.cpp
    test_spanwise_extraction_errors.cpp)
add_executable(pantr_tests ${_pantr_test_sources})
target_link_libraries(pantr_tests PRIVATE pantr::pantr pantr_native_arch pantr_doctest
                                          pantr_cxx_warnings)
# A templated test file instantiated for several dtypes outgrows COFF's default section count
# (MSVC C1128 on test_bspline_fit.cpp).
if(MSVC)
  target_compile_options(pantr_tests PRIVATE /bigobj)
endif()
doctest_discover_tests(pantr_tests PROPERTIES TIMEOUT ${PANTR_TEST_TIMEOUT})

# The scalar SIMD fallback, as the forced-scalar build sees it.
add_executable(pantr_tests_scalar test_main.cpp test_simd.cpp)
target_link_libraries(pantr_tests_scalar PRIVATE pantr::pantr pantr_native_arch pantr_doctest
                                                 pantr_cxx_warnings)
target_compile_definitions(pantr_tests_scalar PRIVATE PANTR_SIMD_FORCE_SCALAR PANTR_TEST_EXPECT_SCALAR)
doctest_discover_tests(pantr_tests_scalar TEST_PREFIX "scalar: "
                       PROPERTIES TIMEOUT ${PANTR_TEST_TIMEOUT})

# Routing through another module's parallel state: a binary of its own, since an attached table
# cannot be detached.
add_executable(pantr_tests_shared test_main.cpp test_shared.cpp)
target_link_libraries(pantr_tests_shared PRIVATE pantr::pantr pantr_native_arch pantr_doctest
                                                 pantr_cxx_warnings)
doctest_discover_tests(pantr_tests_shared PROPERTIES TIMEOUT ${PANTR_TEST_TIMEOUT})

# PANTR_NUM_THREADS wiring: one process per setting, since max_threads() reads it once.
add_executable(pantr_tests_env test_main.cpp test_env.cpp)
target_link_libraries(pantr_tests_env PRIVATE pantr::pantr pantr_native_arch pantr_doctest
                                              pantr_cxx_warnings)
add_test(NAME env.num_threads_lowers_capacity COMMAND pantr_tests_env)
set_tests_properties(env.num_threads_lowers_capacity PROPERTIES
                     ENVIRONMENT "PANTR_NUM_THREADS=2;PANTR_TEST_EXPECT=2")
add_test(NAME env.num_threads_cannot_raise_capacity COMMAND pantr_tests_env)
set_tests_properties(env.num_threads_cannot_raise_capacity PROPERTIES
                     ENVIRONMENT "PANTR_NUM_THREADS=100000;PANTR_TEST_EXPECT=100000")
add_test(NAME env.num_threads_malformed COMMAND pantr_tests_env)
set_tests_properties(env.num_threads_malformed PROPERTIES
                     ENVIRONMENT "PANTR_NUM_THREADS=two;PANTR_TEST_EXPECT=malformed")

# The METIS provider, against the user's METIS (PANTR_WITH_METIS=ON only).
if(TARGET pantr_metis)
  add_executable(pantr_tests_metis test_main.cpp
                                   "${PROJECT_SOURCE_DIR}/providers/metis/tests/test_metis.cpp")
  target_link_libraries(pantr_tests_metis PRIVATE pantr::metis pantr_native_arch pantr_doctest
                                                  pantr_cxx_warnings)
  doctest_discover_tests(pantr_tests_metis PROPERTIES TIMEOUT ${PANTR_TEST_TIMEOUT})
endif()

# --- MPI ------------------------------------------------------------------------------------------
# The distributed algorithms over real MPI, run under mpiexec on 2 and 3 ranks, where pantr::mpi is
# built (an MPI was found). Open MPI refuses more ranks than cores without --oversubscribe.
if(TARGET pantr_mpi)
  add_executable(pantr_tests_mpi mpi/test_mpi_communicator.cpp)
  target_link_libraries(pantr_tests_mpi PRIVATE pantr::mpi pantr_native_arch pantr_doctest
                                                pantr_cxx_warnings)
  target_include_directories(pantr_tests_mpi PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  set(_pantr_mpiexec_flags ${MPIEXEC_PREFLAGS})
  include(PantrMpiexecFlags)
  # The cap keeps a launcher that waits for input from hanging the configure; every launcher's
  # --version returns at once. A probe that fails is reported rather than read as "not Open MPI".
  execute_process(COMMAND "${MPIEXEC_EXECUTABLE}" --version OUTPUT_VARIABLE _pantr_mpiexec_version
                  ERROR_VARIABLE _pantr_mpiexec_version RESULT_VARIABLE _pantr_mpiexec_rc TIMEOUT 30)
  if(NOT _pantr_mpiexec_rc EQUAL 0)
    message(WARNING "pantr: '${MPIEXEC_EXECUTABLE} --version' failed (${_pantr_mpiexec_rc}); the "
                    "MPI tests run without --oversubscribe")
  endif()
  pantr_mpiexec_needs_oversubscribe(_pantr_oversubscribe "${_pantr_mpiexec_version}")
  if(_pantr_oversubscribe)
    list(APPEND _pantr_mpiexec_flags --oversubscribe)
  endif()
  string(JOIN " " _pantr_mpiexec_shown ${_pantr_mpiexec_flags})
  message(STATUS "pantr: the MPI tests run under ${MPIEXEC_EXECUTABLE} ${_pantr_mpiexec_shown}")
  foreach(_n 2 3)
    add_test(NAME mpi.communicator_np${_n}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${_n} ${_pantr_mpiexec_flags}
                     $<TARGET_FILE:pantr_tests_mpi> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(mpi.communicator_np${_n} PROPERTIES TIMEOUT 300)
  endforeach()
endif()
# Which launchers get --oversubscribe, decided from their `mpiexec --version` text.
add_test(NAME mpi.oversubscribe_decision
         COMMAND "${CMAKE_COMMAND}" -DMODULE_DIR=${PROJECT_SOURCE_DIR}/cmake
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/mpi/check_oversubscribe.cmake")

# --- Header rules ---------------------------------------------------------------------------------
# Every public header compiles on its own (self-contained) with a poisoned mpi.h first on the
# include path, so a core header that reaches mpi.h, directly or through another header, fails the
# build. The two MPI headers are the ones allowed to include it: the table of collectives and the
# communicator over it.
set(PANTR_MPI_HEADER_ALLOWED "pantr/mpi/mpi_table.hpp;pantr/mpi/mpi_communicator.hpp")
file(GLOB_RECURSE _pantr_headers CONFIGURE_DEPENDS RELATIVE "${PROJECT_SOURCE_DIR}/include"
     "${PROJECT_SOURCE_DIR}/include/pantr/*.hpp" "${PROJECT_SOURCE_DIR}/include/pantr/*.h")
set(_pantr_header_tus "")
foreach(_h IN LISTS _pantr_headers)
  if(_h IN_LIST PANTR_MPI_HEADER_ALLOWED)
    continue()
  endif()
  string(MAKE_C_IDENTIFIER "${_h}" _id)
  set(_tu "${CMAKE_CURRENT_BINARY_DIR}/header_check/${_id}.cpp")
  file(CONFIGURE OUTPUT "${_tu}" CONTENT "#include <${_h}>\n")
  list(APPEND _pantr_header_tus "${_tu}")
endforeach()
add_library(pantr_header_check OBJECT ${_pantr_header_tus})
target_include_directories(pantr_header_check BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/header_rules/poison_mpi")
target_link_libraries(pantr_header_check PRIVATE pantr::pantr pantr_native_arch pantr_cxx_warnings)

# The poison works: a unit that includes mpi.h through the same include path fails with its message.
add_library(pantr_poison_control OBJECT EXCLUDE_FROM_ALL header_rules/poison_control.cpp)
target_include_directories(pantr_poison_control BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/header_rules/poison_mpi")
add_test(NAME header_rules.poison_mpi_control
         COMMAND "${CMAKE_COMMAND}" --build "${PROJECT_BINARY_DIR}" --target pantr_poison_control)
set_tests_properties(header_rules.poison_mpi_control PROPERTIES
                     PASS_REGULAR_EXPRESSION "poisoned mpi.h reached")

# No header names mpi.h at all, outside the allowed ones (catches a guarded include the compile
# check would not reach).
string(REPLACE ";" "|" _pantr_mpi_allowed_arg "${PANTR_MPI_HEADER_ALLOWED}")
add_test(NAME header_rules.no_mpi_include_text
         COMMAND "${CMAKE_COMMAND}" -DINCLUDE_DIR=${PROJECT_SOURCE_DIR}/include
                 "-DALLOWED=${_pantr_mpi_allowed_arg}" -P "${CMAKE_CURRENT_SOURCE_DIR}/header_rules/check_no_mpi.cmake")

# config.hpp rejects fast-math, under each flag that enables it. MSVC has /fp:fast only: no flag of
# its own assumes finite math.
if(MSVC)
  set(_pantr_fast_math_flags /fp:fast)
else()
  set(_pantr_fast_math_flags -ffast-math -ffinite-math-only)
endif()
set(_pantr_fast_math_tests "")
foreach(_flag ${_pantr_fast_math_flags})
  string(MAKE_C_IDENTIFIER "${_flag}" _id)
  string(REGEX REPLACE "[/:]" "-" _name "${_flag}")
  add_library(pantr_reject${_id} OBJECT EXCLUDE_FROM_ALL header_rules/fast_math_probe.cpp)
  target_link_libraries(pantr_reject${_id} PRIVATE pantr::pantr)
  target_compile_options(pantr_reject${_id} PRIVATE ${_flag})
  add_test(NAME header_rules.rejects${_name}
           COMMAND "${CMAKE_COMMAND}" --build "${PROJECT_BINARY_DIR}" --target pantr_reject${_id})
  set_tests_properties(header_rules.rejects${_name} PROPERTIES
                       PASS_REGULAR_EXPRESSION "must not be compiled with fast-math")
  list(APPEND _pantr_fast_math_tests header_rules.rejects${_name})
endforeach()

# Every pinned dependency commit is listed, with its license, in THIRD_PARTY_NOTICES.md.
add_test(NAME notices.pins_listed
         COMMAND "${CMAKE_COMMAND}" -DDEPS_FILE=${PROJECT_SOURCE_DIR}/cmake/PantrDependencies.cmake
                 -DNOTICES_FILE=${PROJECT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/header_rules/check_notices.cmake")

# The umbrella header includes every public header of pantr::pantr.
add_test(NAME header_rules.umbrella_complete
         COMMAND "${CMAKE_COMMAND}" -DINCLUDE_DIR=${PROJECT_SOURCE_DIR}/include
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/header_rules/check_umbrella.cmake")

# Every script the tests run with `cmake -P` sets its policies, so it behaves alike on every CMake.
add_test(NAME header_rules.scripts_set_policies
         COMMAND "${CMAKE_COMMAND}" -DSCRIPT_DIR=${CMAKE_CURRENT_SOURCE_DIR}
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/header_rules/check_script_policies.cmake")

# --- Installed package ---------------------------------------------------------------------------
# Install this build to a fresh prefix, then configure, build and run cpp/tests/consumer against
# that prefix alone.
add_test(NAME install.consumer
         COMMAND "${CMAKE_COMMAND}" -DBUILD_DIR=${PROJECT_BINARY_DIR}
                 -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/consumer_run
                 -DCONSUMER_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/consumer
                 -DCXX_COMPILER=${CMAKE_CXX_COMPILER} -DGENERATOR=${CMAKE_GENERATOR}
                 -DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM} -DMT_PROGRAM=${CMAKE_MT}
                 -DBUILD_TYPE=${CMAKE_BUILD_TYPE}
                 "-DCOMPONENTS=$<$<TARGET_EXISTS:pantr_mpi>:mpi>|$<$<TARGET_EXISTS:pantr_metis>:metis>"
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/consumer/run_consumer_test.cmake")
set_tests_properties(install.consumer PROPERTIES TIMEOUT 600)

# The exported targets carry no ISA flag even when pantr itself is built with PANTR_NATIVE_ARCH=ON.
set(_pantr_dep_sources "")
foreach(_dep EIGEN SPECTRA MDSPAN BOOST_MULTIPRECISION BOOST_CONFIG)
  string(TOLOWER "${_dep}" _lower)
  list(APPEND _pantr_dep_sources "-DFETCHCONTENT_SOURCE_DIR_PANTR_${_dep}=${pantr_${_lower}_SOURCE_DIR}")
endforeach()
string(REPLACE ";" "|" _pantr_dep_sources "${_pantr_dep_sources}")
add_test(NAME install.native_flag_not_exported
         COMMAND "${CMAKE_COMMAND}" -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
                 -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/native_export_run
                 -DCXX_COMPILER=${CMAKE_CXX_COMPILER} -DGENERATOR=${CMAKE_GENERATOR}
                 -DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM} "-DDEP_SOURCES=${_pantr_dep_sources}"
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/consumer/run_native_export_test.cmake")
set_tests_properties(install.native_flag_not_exported PROPERTIES TIMEOUT 600)

# The tests above drive `cmake --build` or `cmake --install` on this very build tree; two of them at
# once would regenerate it concurrently.
set_tests_properties(header_rules.poison_mpi_control ${_pantr_fast_math_tests} install.consumer
                     PROPERTIES RESOURCE_LOCK pantr_build_tree)

# The tests registered here by add_test take the default timeout unless they set their own (the
# doctest cases take it as they are discovered, above). Keep this last: a test added below it gets
# no timeout.
get_property(_pantr_registered_tests DIRECTORY PROPERTY TESTS)
foreach(_test IN LISTS _pantr_registered_tests)
  get_test_property(${_test} TIMEOUT _timeout)
  if(NOT _timeout)
    set_tests_properties(${_test} PROPERTIES TIMEOUT ${PANTR_TEST_TIMEOUT})
  endif()
endforeach()
