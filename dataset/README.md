# Datasets

## ROBIN

SIREN used [ROBIN](https://github.com/ky66/ROBIN) for training and validation.
PreQ1, SAM-II, TPP and ZTP were held out for testing
([Yazdani et al., 2023](https://doi.org/10.1002/anie.202211358)).

## HIV-1 TAR

The two libraries from [Ganser et al., 2018](https://doi.org/10.1038/s41594-018-0062-4)
were used for independent evaluation. The original high-throughput screen is
available as [PubChem BioAssay 1259389](https://pubchem.ncbi.nlm.nih.gov/bioassay/1259389).

| Library | Binders | Non-binders | Original data | Benchmark input |
| --- | ---: | ---: | --- | --- |
| Full | 78 | 103,349 | [CSV](benchmarks/TAR.csv) | [CSV](benchmarks/TAR_ph74.csv) |
| Property-matched optimized | 14 | 637 | [CSV](benchmarks/TAR_Optimized_library.csv) | [CSV](benchmarks/TAR_Optimized_library_ph74.csv) |

Both libraries contain `SMILES` and `Label` (1 for binders, 0 for non-binders).
The [benchmark script](../README.md#reproduce-the-tar-benchmarks) uses the
tables with an additional `Protonated_SMILES` column.

The repository's software license does not grant rights to third-party
datasets. Consult the original sources for reuse terms.
