! SURF_BODYFORCE parameters (my_croco OCEAN/rhs3d.F), written by
! run_cases.py from the case definition (step 2c). See the default
! OCEAN/surf_bodyforce.h for the meaning of each parameter.
      real bf_F0, bf_alpha, bf_beta, bf_x0, bf_x1, bf_Dtaper, bf_tramp
      parameter (bf_F0=${bf_F0}, bf_alpha=${bf_alpha},
     &           bf_beta=${bf_beta}, bf_x0=${bf_x0},
     &           bf_x1=${bf_x1}, bf_Dtaper=${bf_Dtaper},
     &           bf_tramp=${bf_tramp})
