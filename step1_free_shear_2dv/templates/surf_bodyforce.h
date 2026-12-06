! SURF_BODYFORCE parameters (rhs3d.F patched with
! common/croco_patches/surf_bodyforce.patch), written by run_cases.py from
! the case definition (step 2c):
!   bf_F0      acceleration in the layer [m/s2]
!   bf_alpha   depth of the layer base / local water depth
!   bf_beta    half-thickness of the tanh base / local water depth
!   bf_x0      X(x) = 0 for x <= bf_x0 [m, grid coordinate]
!   bf_x1      X(x) = 1 for x >= bf_x1 [m, grid coordinate]
!   bf_Dtaper  shoreline taper depth [m]
      real bf_F0, bf_alpha, bf_beta, bf_x0, bf_x1, bf_Dtaper
      parameter (bf_F0=${bf_F0}, bf_alpha=${bf_alpha},
     &           bf_beta=${bf_beta}, bf_x0=${bf_x0},
     &           bf_x1=${bf_x1}, bf_Dtaper=${bf_Dtaper})
