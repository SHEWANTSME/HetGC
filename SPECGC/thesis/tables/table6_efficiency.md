| Dataset | Comp | Random* | Herding | GCond* | DosCond* | **HetGC** | HetGC mem | HetGC #params |
|---|---|---|---|---|---|---|---|---|
| squirrel | 0.05 | 3.6ms | 1.19s | 3.2ms | 3.4ms | **3.64s** | 542.7MB | 543,393 |
| chameleon | 0.05 | 2.4ms | 857.2ms | 2.3ms | 2.6ms | **2.67s** | 126.8MB | 265,164 |
| actor | 0.05 | 3.3ms | 998.7ms | 3.0ms | 3.1ms | **3.50s** | 690.3MB | 354,540 |
| wisconsin | 0.10 | 1.9ms | 780.2ms | 2.1ms | 1.9ms | **3.25s** | 10.3MB | 42,600 |
| cora | 0.05 | 2.0ms | 765.5ms | 1.9ms | 2.0ms | **4.37s** | 129.1MB | 193,588 |
| citeseer | 0.05 | 2.2ms | 824.3ms | 2.0ms | 2.0ms | **4.04s** | 288.4MB | 614,862 |

*Notes*: Columns marked with `*` are GraphSlim eval-only cache-load times (not real condensation cost). **Herding** is the only baseline that runs its actual condensation procedure each time, so it is the only baseline directly comparable to HetGC's wall-clock. HetGC time/memory/#params are measured via `scripts/efficiency_c7_0505.sh` (3 seeds, mean). See §4.7 for Big-O comparison with GCond / DosCond and the discussion of the eval-only limitation.
