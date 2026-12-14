# ZEDProfiler resource profile: 20261209_080850_NF0014_T1_C4-2

- image set: NF0014_T1 C4-2
- started: 2026-12-09T08:08:50-07:00
- host: pine, 32 CPUs, 125 GB RAM, load 8.87 12.57 12.84
- git: df5bc34
- threads: OMP_NUM_THREADS=unset, OPENBLAS_NUM_THREADS=unset
- finished: 2026-12-09T15:13:54-07:00

## Stages (CPU run: py-spy)

| stage     | seconds | peak_rss_gb | mean_cpu_percent | max_threads |
| :-------- | ------: | ----------: | ---------------: | ----------: |
| start     |    38.3 |         0.3 |             18.9 |          65 |
| load      |      22 |         1.5 |              2.3 |          65 |
| Nuclei    |  1100.4 |           3 |            276.2 |          65 |
| Cell      |  6847.8 |         3.4 |            135.5 |          65 |
| Cytoplasm |  6945.3 |         2.6 |            125.3 |          65 |
| Organoid  |  7617.5 |           6 |             25.5 |          65 |

## Stages (memory run: memray adds time)

| stage     | seconds | peak_rss_gb | mean_cpu_percent | max_threads |
| :-------- | ------: | ----------: | ---------------: | ----------: |
| start     |    82.1 |         0.3 |             11.2 |          66 |
| load      |   159.1 |         1.6 |              0.9 |          66 |
| Nuclei    |   253.4 |           3 |           1447.5 |          66 |
| Cell      |   900.8 |         3.5 |             1134 |          66 |
| Cytoplasm |   895.8 |         3.2 |           1148.3 |          66 |
| Organoid  |   552.4 |         6.7 |              249 |          66 |

## CPU (py-spy --native, 2160092 samples, all threads)

### Self time, any frame

| frame                                                                                                                                                     | samples | % self |
| :-------------------------------------------------------------------------------------------------------------------------------------------------------- | ------: | -----: |
| NI_ZoomShift (\_nd_image.cpython-313-x86_64-linux-gnu.so)                                                                                                 |  838453 |   38.8 |
| (\_texture.cpython-313-x86_64-linux-gnu.so)                                                                                                               |  196146 |    9.1 |
| NI_GeometricTransform (\_nd_image.cpython-313-x86_64-linux-gnu.so)                                                                                        |   98856 |    4.6 |
| \_aligned_contig_cast_ushort_to_double (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                               |   74799 |    3.5 |
| DOUBLE_divide_X86_V3 (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                 |   70854 |    3.3 |
| argpartition_unrolled<avx2_vector<double>, avx2_vector<unsigned long>, 4, double> (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                    |   57188 |    2.6 |
| DOUBLE_subtract_X86_V3 (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                               |   57019 |    2.6 |
| aquicksort\_<npy::integral_type<unsigned short, (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                      |   51647 |    2.4 |
| DOUBLE_multiply_X86_V3 (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                               |   45561 |    2.1 |
| DOUBLE_absolute (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                      |   43707 |      2 |
| array_boolean_subscript (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                              |   40800 |    1.9 |
| exec*blas_async_wait (libscipy_openblas64*-4b78795a.so)                                                                                                   |   40698 |    1.9 |
| DOUBLE_pairwise_sum (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                  |   40405 |    1.9 |
| get_spline_interpolation_weights (\_nd_image.cpython-313-x86_64-linux-gnu.so)                                                                             |   37134 |    1.7 |
| mapiter_set (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                          |   21553 |      1 |
| std::**introsort_loop<unsigned long\*, long, **gnu_cxx::\_\_ops::\_Iter_comp_iter<std_argsort<double>(\_multiarray_umath.cpython-313-x86_64-linux-gnu.so) |   19510 |    0.9 |
| unique_numeric<unsigned short, &hash_integer<unsigned short>(\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                          |   19313 |    0.9 |
| arr_bincount (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                         |   18779 |    0.9 |
| use_0_0\_\_pyx_pw_7skimage_10morphology_16_grayreconstruct_3reconstruction_loop (\_grayreconstruct.cpython-313-x86_64-linux-gnu.so)                       |   18374 |    0.9 |
| DOUBLE_equal_X86_V3 (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                  |   17973 |    0.8 |
| DOUBLE_maximum_X86_V3 (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                |   16133 |    0.7 |
| 0x705acb9a0851 (libc.so.6)                                                                                                                                |   15657 |    0.7 |
| NI_MinOrMaxFilter (\_nd_image.cpython-313-x86_64-linux-gnu.so)                                                                                            |   15245 |    0.7 |
| NI_FindObjects (\_nd_image.cpython-313-x86_64-linux-gnu.so)                                                                                               |   12163 |    0.6 |
| npy_fnv1a (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                            |    9921 |    0.5 |

### Self time, C/native frames only

| frame                                                                                                                                                     | samples | % self |
| :-------------------------------------------------------------------------------------------------------------------------------------------------------- | ------: | -----: |
| NI_ZoomShift (\_nd_image.cpython-313-x86_64-linux-gnu.so)                                                                                                 |  838453 |   38.8 |
| (\_texture.cpython-313-x86_64-linux-gnu.so)                                                                                                               |  196146 |    9.1 |
| NI_GeometricTransform (\_nd_image.cpython-313-x86_64-linux-gnu.so)                                                                                        |   98856 |    4.6 |
| \_aligned_contig_cast_ushort_to_double (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                               |   74799 |    3.5 |
| DOUBLE_divide_X86_V3 (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                 |   70854 |    3.3 |
| argpartition_unrolled<avx2_vector<double>, avx2_vector<unsigned long>, 4, double> (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                    |   57188 |    2.6 |
| DOUBLE_subtract_X86_V3 (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                               |   57019 |    2.6 |
| aquicksort\_<npy::integral_type<unsigned short, (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                      |   51647 |    2.4 |
| DOUBLE_multiply_X86_V3 (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                               |   45561 |    2.1 |
| DOUBLE_absolute (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                      |   43707 |      2 |
| array_boolean_subscript (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                              |   40800 |    1.9 |
| exec*blas_async_wait (libscipy_openblas64*-4b78795a.so)                                                                                                   |   40698 |    1.9 |
| DOUBLE_pairwise_sum (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                  |   40405 |    1.9 |
| get_spline_interpolation_weights (\_nd_image.cpython-313-x86_64-linux-gnu.so)                                                                             |   37134 |    1.7 |
| mapiter_set (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                          |   21553 |      1 |
| std::**introsort_loop<unsigned long\*, long, **gnu_cxx::\_\_ops::\_Iter_comp_iter<std_argsort<double>(\_multiarray_umath.cpython-313-x86_64-linux-gnu.so) |   19510 |    0.9 |
| unique_numeric<unsigned short, &hash_integer<unsigned short>(\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                          |   19313 |    0.9 |
| arr_bincount (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                         |   18779 |    0.9 |
| use_0_0\_\_pyx_pw_7skimage_10morphology_16_grayreconstruct_3reconstruction_loop (\_grayreconstruct.cpython-313-x86_64-linux-gnu.so)                       |   18374 |    0.9 |
| DOUBLE_equal_X86_V3 (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                  |   17973 |    0.8 |
| DOUBLE_maximum_X86_V3 (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                |   16133 |    0.7 |
| 0x705acb9a0851 (libc.so.6)                                                                                                                                |   15657 |    0.7 |
| NI_MinOrMaxFilter (\_nd_image.cpython-313-x86_64-linux-gnu.so)                                                                                            |   15245 |    0.7 |
| NI_FindObjects (\_nd_image.cpython-313-x86_64-linux-gnu.so)                                                                                               |   12163 |    0.6 |
| npy_fnv1a (\_multiarray_umath.cpython-313-x86_64-linux-gnu.so)                                                                                            |    9921 |    0.5 |

### Total time, Python functions

| frame                                                      | samples | % total |
| :--------------------------------------------------------- | ------: | ------: |
| <module> (profile_image_set.py)                            | 2158050 |    99.9 |
| main (profile_image_set.py)                                | 2157990 |    99.9 |
| extract_compartment_profile (run_zedprofiler_image_set.py) | 2154387 |    99.7 |
| run_timed (run_zedprofiler_image_set.py)                   | 2123475 |    98.3 |
| <lambda> (run_zedprofiler_image_set.py)                    | 2123429 |    98.3 |
| compute_texture (texture.py)                               | 1114835 |    51.6 |
| resample_to_isotropic (texture.py)                         |  847007 |    39.2 |
| zoom (\_interpolation.py)                                  |  846865 |    39.2 |
| compute_colocalization (colocalization.py)                 |  641334 |    29.7 |
| calculate_colocalization (colocalization.py)               |  595699 |    27.6 |
| bisection_costes_threshold_calculation (colocalization.py) |  465458 |    21.5 |
| pearsonr (\_stats_py.py)                                   |  333848 |    15.5 |
| compute_granularity (granularity.py)                       |  319809 |    14.8 |
| haralick (texture.py)                                      |  224175 |    10.4 |
| haralick_features (texture.py)                             |  223944 |    10.4 |
| all_cmatrices (texture.py)                                 |  197221 |     9.1 |
| cooccurence (texture.py)                                   |  197200 |     9.1 |
| map_coordinates (\_interpolation.py)                       |  156164 |     7.2 |
| reconstruction (grayreconstruct.py)                        |  118689 |     5.5 |
| \_wrapfunc (fromnumeric.py)                                |  106937 |       5 |
| argsort (fromnumeric.py)                                   |   97977 |     4.5 |
| xp_vector_norm (\_array_api.py)                            |   60689 |     2.8 |
| norm (\_linalg.py)                                         |   59963 |     2.8 |
| format_morphology_feature_name (feature_writing_utils.py)  |   59811 |     2.8 |
| validate (container.py)                                    |   53866 |     2.5 |

## Memory (memray --native)

```

📏 Total allocations:
	9253112

📦 Total memory allocated:
	2.593TB

📈 Peak memory usage:
	7.762GB

📊 Histogram of allocation size:
	min: 1.000B
	----------------------------------------------
	< 8.000B   :  500305 ▇▇▇▇
	< 65.000B  : 3906911 ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇
	< 531.000B : 2393103 ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇
	< 4.305kB  : 1689518 ▇▇▇▇▇▇▇▇▇▇▇
	< 34.876kB :  113594 ▇
	< 282.515kB:  216841 ▇▇
	< 2.288MB  :  228401 ▇▇
	< 18.538MB :  183027 ▇▇
	< 150.163MB:   19413 ▇
	<=1.216GB  :    1999 ▇
	----------------------------------------------
	max: 1.216GB

📂 Allocator type distribution:
	 MALLOC: 9065581
	 REALLOC: 90565
	 CALLOC: 59090
	 MMAP: 37725
	 POSIX_MEMALIGN: 151

🥇 Top 5 largest allocating locations (by size):
	- pearsonr:/home/lippincm/Documents/NF1_3D_organoid_profiling_pipeline/.venv/lib/python3.13/site-packages/scipy/stats/_stats_py.py:4796 -> 282.984GB
	- _asarray:/home/lippincm/Documents/NF1_3D_organoid_profiling_pipeline/.venv/lib/python3.13/site-packages/scipy/_lib/_array_api.py:107 -> 282.925GB
	- norm:/home/lippincm/Documents/NF1_3D_organoid_profiling_pipeline/.venv/lib/python3.13/site-packages/numpy/linalg/_linalg.py:2820 -> 282.925GB
	- pearsonr:/home/lippincm/Documents/NF1_3D_organoid_profiling_pipeline/.venv/lib/python3.13/site-packages/scipy/stats/_stats_py.py:4770 -> 141.484GB
	- pearsonr:/home/lippincm/Documents/NF1_3D_organoid_profiling_pipeline/.venv/lib/python3.13/site-packages/scipy/stats/_stats_py.py:4769 -> 141.484GB

🥇 Top 5 largest allocating locations (by number of allocations):
	- cast:/home/lippincm/Documents/NF1_3D_organoid_profiling_pipeline/.venv/lib/python3.13/site-packages/pyarrow/compute.py:415 -> 2371733
	- _from_sequence:/home/lippincm/Documents/NF1_3D_organoid_profiling_pipeline/.venv/lib/python3.13/site-packages/pandas/core/arrays/string_arrow.py:294 -> 929961
	- _cast_pointwise_result:/home/lippincm/Documents/NF1_3D_organoid_profiling_pipeline/.venv/lib/python3.13/site-packages/pandas/core/arrays/string_arrow.py:190 -> 916640
	- zoom:/home/lippincm/Documents/NF1_3D_organoid_profiling_pipeline/.venv/lib/python3.13/site-packages/scipy/ndimage/_interpolation.py:892 -> 330956
	- __getitem__:/home/lippincm/Documents/NF1_3D_organoid_profiling_pipeline/.venv/lib/python3.13/site-packages/pandas/core/arrays/arrow/array.py:1128 -> 330108

```
