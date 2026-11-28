import os, shutil, pandas as pd, fis
from fuzzy2 import run
R='../results'; V=R+'/v2'
o = run(lambda: fis.FuzzyStressExercise(cols={'sweat':'sweat_rel','heart':'hr','motion':'hf'})); o.to_csv(f'{V}/pred_Fuzzy_population.csv', index=False)
cp = {'pred2_hf.csv':'pred_Fuzzy_vibration.csv','pred2_base.csv':'pred_Fuzzy_swing.csv',
 'predhf_Logistic_Regression_3.csv':'pred_LR.csv','predhf_Gaussian_NB_3.csv':'pred_NB.csv','predhf_Decision_tree_depth_3_3.csv':'pred_DT.csv',
 'predhf_k-NN_k15_3.csv':'pred_kNN.csv','predhf_SVM_RBF_3.csv':'pred_SVM.csv','predhf_MLP_32-16_3.csv':'pred_MLP.csv',
 'predhf_Random_Forest_3.csv':'pred_RF.csv','predhf_XGBoost_3.csv':'pred_XGB3.csv','predhf_XGBoost_all.csv':'pred_XGB9.csv'}
for a,b in cp.items(): shutil.copy(f'{R}/{a}', f'{V}/{b}')
from experiments import NO_MOTION_RULES
o = run(lambda: fis.FuzzyStressExercise(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}, rules=NO_MOTION_RULES)); o.to_csv(f'{V}/pred_Fuzzy_no_movement.csv', index=False)
print(sorted(os.listdir(V)))
