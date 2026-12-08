Dwell@30 as the required run length k grows (patient-level):

| row | k=3 | k=5 | k=10 | k=15 | k=20 | k=30 |
|---|---:|---:|---:|---:|---:|---:|
| task3a_retrieval:no_op | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 |
| step1_reach80__val:no_op | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 |
| atlas_retrieval_oracle_image__vjepa2_vitl:atlas_retrieval_oracle_image | 0.23 | 0.20 | 0.20 | 0.20 | 0.20 | 0.18 |
| atlas_wrong_l0.3_h1:atlas_aux_coord | 0.20 | 0.20 | 0.12 | 0.12 | 0.12 | 0.10 |
| step1_reach80__val:random | 0.22 | 0.21 | 0.18 | 0.17 | 0.16 | 0.16 |
| task3a_retrieval:random | 0.23 | 0.22 | 0.18 | 0.18 | 0.15 | 0.15 |
| combo_goal_image__vjepa2_vitl:atlas_goal_image_oracle_image | 0.25 | 0.23 | 0.20 | 0.20 | 0.20 | 0.20 |
| combo_goal_image__vjepa2_vitl:atlas_goal_image_greedy | 0.32 | 0.27 | 0.20 | 0.17 | 0.13 | 0.10 |
| atlas_retrieval_h1__dinov2_vits14:atlas_retrieval_greedy | 0.30 | 0.30 | 0.28 | 0.27 | 0.27 | 0.20 |
| task3a_retrieval:retrieval_belief_wrong | 0.40 | 0.35 | 0.28 | 0.20 | 0.18 | 0.05 |
| atlas_retrieval_h1__vjepa2_vitl:atlas_retrieval_greedy | 0.40 | 0.38 | 0.32 | 0.28 | 0.23 | 0.20 |
| atlas_retrieval_patient_target_h1__vjepa2_vitl:atlas_retrieval_patient_target_greedy | 0.38 | 0.38 | 0.33 | 0.30 | 0.25 | 0.17 |
| combo_staged_odometry__vjepa2_vitl:retrieval_belief_wm_odometry | 0.42 | 0.42 | 0.37 | 0.35 | 0.32 | 0.23 |
| image_goal_greedy_h1:image_goal_greedy | 0.45 | 0.45 | 0.38 | 0.33 | 0.28 | 0.18 |
| atlas_retrieval_h1__vjepa2_vitl:atlas_retrieval | 0.53 | 0.48 | 0.43 | 0.40 | 0.38 | 0.28 |
| atlas_control_l0.3_h1:atlas_aux_coord | 0.53 | 0.50 | 0.43 | 0.38 | 0.28 | 0.20 |
| atlas_retrieval_patient_target_h1__vjepa2_vitl:atlas_retrieval_patient_target | 0.60 | 0.57 | 0.50 | 0.47 | 0.42 | 0.35 |
| image_goal_h1:image_goal | 0.63 | 0.57 | 0.45 | 0.35 | 0.30 | 0.20 |
| atlas_control_l1.0_h1:atlas_aux_coord | 0.62 | 0.58 | 0.52 | 0.47 | 0.40 | 0.28 |
| cem_wm_odometry__vjepa2_vitl:retrieval_belief_wm_odometry_cem | 0.60 | 0.58 | 0.50 | 0.45 | 0.43 | 0.30 |
| atlas_aux_coord_l0.3_h1:atlas_aux_coord | 0.58 | 0.58 | 0.48 | 0.40 | 0.33 | 0.27 |
| atlas_retrieval_h1__dinov2_vits14:atlas_retrieval | 0.60 | 0.60 | 0.53 | 0.48 | 0.35 | 0.25 |
| combo_goal_image__vjepa2_vitl:atlas_goal_image | 0.63 | 0.62 | 0.52 | 0.40 | 0.28 | 0.20 |
| combo_staged_odometry__vjepa2_vitl:atlas_two_stage | 0.65 | 0.63 | 0.57 | 0.48 | 0.40 | 0.23 |
| task3a_retrieval:retrieval_single | 0.67 | 0.63 | 0.55 | 0.50 | 0.40 | 0.28 |
| task3a_retrieval:retrieval_belief | 0.77 | 0.70 | 0.53 | 0.47 | 0.35 | 0.22 |
| task3a_retrieval:retrieval_belief_oracle_frame | 0.73 | 0.70 | 0.57 | 0.48 | 0.35 | 0.27 |
| cem_belief__vjepa2_vitl:retrieval_single_cem | 0.80 | 0.78 | 0.72 | 0.63 | 0.50 | 0.37 |
| cem_belief__vjepa2_vitl:retrieval_belief_cem | 0.83 | 0.80 | 0.67 | 0.53 | 0.43 | 0.30 |
| step1_reach80__val:oracle_geometry | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

How far the probe still travels inside a qualifying window:

| row | k=5 | k=10 | k=20 |
|---|---:|---:|---:|
| atlas_aux_coord_l0.3_h1:atlas_aux_coord | 5.9 mm | 10.1 mm | 16.0 mm |
| atlas_control_l0.3_h1:atlas_aux_coord | 7.9 mm | 11.5 mm | 17.9 mm |
| atlas_control_l1.0_h1:atlas_aux_coord | 6.5 mm | 15.7 mm | 21.2 mm |
| atlas_retrieval_h1__dinov2_vits14:atlas_retrieval | 4.4 mm | 8.2 mm | 14.1 mm |
| atlas_retrieval_h1__dinov2_vits14:atlas_retrieval_greedy | 3.4 mm | 5.4 mm | 7.9 mm |
| atlas_retrieval_h1__vjepa2_vitl:atlas_retrieval | 5.5 mm | 8.6 mm | 14.0 mm |
| atlas_retrieval_h1__vjepa2_vitl:atlas_retrieval_greedy | 4.0 mm | 7.2 mm | 15.0 mm |
| atlas_retrieval_oracle_image__vjepa2_vitl:atlas_retrieval_oracle_image | 3.5 mm | 6.5 mm | 10.3 mm |
| atlas_retrieval_patient_target_h1__vjepa2_vitl:atlas_retrieval_patient_target | 4.4 mm | 7.9 mm | 11.6 mm |
| atlas_retrieval_patient_target_h1__vjepa2_vitl:atlas_retrieval_patient_target_greedy | 3.3 mm | 6.0 mm | 10.3 mm |
| atlas_wrong_l0.3_h1:atlas_aux_coord | 1.7 mm | 2.1 mm | 4.4 mm |
| cem_belief__vjepa2_vitl:retrieval_belief_cem | 8.7 mm | 14.5 mm | 20.2 mm |
| cem_belief__vjepa2_vitl:retrieval_single_cem | 8.5 mm | 14.3 mm | 18.8 mm |
| cem_wm_odometry__vjepa2_vitl:retrieval_belief_wm_odometry_cem | 5.8 mm | 10.0 mm | 15.4 mm |
| combo_goal_image__vjepa2_vitl:atlas_goal_image | 6.0 mm | 12.2 mm | 17.5 mm |
| combo_goal_image__vjepa2_vitl:atlas_goal_image_greedy | 5.9 mm | 11.5 mm | 17.7 mm |
| combo_goal_image__vjepa2_vitl:atlas_goal_image_oracle_image | 3.4 mm | 7.2 mm | 7.9 mm |
| combo_staged_odometry__vjepa2_vitl:atlas_two_stage | 8.0 mm | 11.1 mm | 18.3 mm |
| combo_staged_odometry__vjepa2_vitl:retrieval_belief_wm_odometry | 3.3 mm | 5.9 mm | 9.3 mm |
| image_goal_greedy_h1:image_goal_greedy | 6.5 mm | 9.7 mm | 15.9 mm |
| image_goal_h1:image_goal | 7.7 mm | 18.7 mm | 23.4 mm |
| step1_reach80__val:no_op | 0.0 mm | 0.0 mm | 0.0 mm |
| step1_reach80__val:oracle_geometry | 12.1 mm | 27.0 mm | 28.0 mm |
| step1_reach80__val:random | 4.0 mm | 5.2 mm | 8.8 mm |
| task3a_retrieval:no_op | 0.0 mm | 0.0 mm | 0.0 mm |
| task3a_retrieval:random | 4.2 mm | 5.7 mm | 9.2 mm |
| task3a_retrieval:retrieval_belief | 5.4 mm | 9.6 mm | 17.8 mm |
| task3a_retrieval:retrieval_belief_oracle_frame | 5.9 mm | 10.1 mm | 16.8 mm |
| task3a_retrieval:retrieval_belief_wrong | 8.6 mm | 10.9 mm | 16.8 mm |
| task3a_retrieval:retrieval_single | 5.4 mm | 9.6 mm | 16.1 mm |
