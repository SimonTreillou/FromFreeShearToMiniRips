/*
   FromFreeShearToMiniRips -- step 1: free shear layer, flat bottom.
   Generated from templates/cppdefs.h by run_cases.py (case: ${name}).

   No analytical test case (testcase_name = ''): grid and initial state
   are read from netCDF files written by make_inputs (common/crocoio.py).
*/
#${mpi}  MPI
#define NBQ              /* non-hydrostatic: KH billows have aspect ratio O(1) */
#define SOLVE3D
#${ew_periodic}  EW_PERIODIC
#${wet_dry}  WET_DRY
#${ns_periodic}  NS_PERIODIC
                         /* Momentum advection (see run_cases.py: adv) */
#define UV_ADV
#define UV_HADV_${uv_hadv}
#define UV_VADV_${uv_vadv}
#define W_HADV_${w_hadv}
#define W_VADV_${w_vadv}
                         /* Explicit viscosity: visc2 on u (along s = horizontal
                            for a flat bottom), Akv_bak on u and w (NBQ_WDIF).
                            CROCO has no horizontal viscosity on w under NBQ. */
#define UV_VIS2
#define UV_MIX_S
#${nbq_wdif}  NBQ_WDIF
                         /* 'temp' is a passive dye: Tcoef = 0 in croco.nml */
#define TS_HADV_WENO5
#define TS_VADV_WENO5
#define TS_DIF2
#define TS_MIX_S
#undef  SALINITY
                         /* Zero surface/bottom fluxes, no drag */
#define ANA_SMFLUX
#define ANA_STFLUX
#define ANA_BTFLUX
#define ANA_SSFLUX
#define ANA_BSFLUX
#define NO_FRCFILE
                         /* Step 2c: analytical body force in an upper layer
                            (patched rhs3d.F and surf_bodyforce.h in the run
                            directory: common/croco_patches) */
#${surf_bodyforce}  SURF_BODYFORCE
#${pgf_flat}  PGF_FLAT_BOTTOM

#include "cppdefs_dev.h"
                         /* Sloping bed (step 2c): NBQ w = u dz_b/dx at the bed
                            instead of w = 0 (free slip, consistent with zero
                            drag). After cppdefs_dev.h, which undefines it. */
#${nbq_freeslip}  NBQ_FREESLIP
#include "set_global_definitions.h"
