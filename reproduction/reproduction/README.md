# FAPbI3 (211) single-grain mirror check

This example uses the 48-atom examples/FAPbI3/POSCAR-bulk already included in GBMaker-improved.zip (5830d5d). The script takes the first (211) grain in the input-cell basis with molecules=True and relative_to_bulk=True, leaves the default repeat counts in place and sets orthogonal_c=True. The in-plane lattice angle is 81.289°. The x-only and z-only reflections each act on the same grain.

Activate an environment containing the supplied GBMaker dependencies and unpack both ZIP files. From the directory containing this README, set the checkout path to the folder containing GBMaker's pyproject.toml and run:

    checkout=/path/to/unpacked/gbmaker
    PYTHONPATH="$checkout" python check_mirror.py "$checkout/examples/FAPbI3/POSCAR-bulk"

The script writes three element-sorted POSCARs into output/ and checks them after reloading. The matching reference files are in reference/. All three structures contain 192 atoms. With Python 3.12.3 and pymatgen 2026.3.23 the counts were:

| Single-grain operation | Whole FA | Isolated H |
| --- | ---: | ---: |
| Before reflection | 16 | 0 |
| x reflection only | 13 | 4 |
| z reflection only | 16 | 0 |

The check uses minimum-image distances with C–N ≤ 1.60 Å and C–H/N–H ≤ 1.25 Å. A whole formamidinium (FA) has a C bonded to two N and one H, each N bonded to the C and two H, and five distinct H each bonded to one parent. An isolated H has no C or N within 1.25 Å.

The script also follows each original organic bond in the unsorted grain across the x reflection. Five original bonds exceed the cutoffs after reflection. One C–N distance changes from 1.309006 to 8.519810 Å. Site indices in this trace refer to the unsorted in-memory grain.
