ROOT="your_project_root_absolute_path"
export CUDA_VISIBLE_DEVICES=2


##################diffseg

# sd1.5

# python run_diffseg.py --task val --data_type rs --sd_category sd1.5 --segmentor Diffseg \
# 	--data_root ${ROOT}/data/deepglobe/ \
# 	--outdir ${ROOT}/output/diffseg \
#   	--sd_path ${ROOT}/dataroot/models/runwayml/stable-diffusion-v1-5 \
# 	--mission_tag sd1-5-diffseg_baseline \
# 	--use_timesteps 300 \
# 	# --lora_model_path ${ROOT}/output/train/AIDMerge_diffseg_Model/checkpoint-22100 \
# 	# --refinement True \

# #sdxl 
# python run_diffseg.py --task val --data_type rs --sd_category sdxl --segmentor Diffseg \
# 	--data_root ${ROOT}/data/deepglobe/ \
# 	--outdir ${ROOT}/output/diffseg \
#     --sd_path ${ROOT}/dataroot/models/stabilityai/stable-diffusion-xl-base-1.0 \
# 	--mission_tag sdxl-diffseg_baseline \
# 	--use_timesteps 300 \
# 	--kl_threshold 0.1,0.1,0.1 \
# 	# --lora_model_path ${ROOT}/diffusers-dev1/output/train/deepglobeXL_lora4diffseg_Model/checkpoint-6300


###################rs-diffseg

# # # #sdxl rs-diffseg
# python run_diffseg.py --task val --data_type rs --sd_category sdxl --segmentor RS-Diffseg \
# 	--data_root ${ROOT}/data/potsdam/ \
# 	--outdir ${ROOT}/output/diffseg \
#    --sd_path ${ROOT}/dataroot/models/stabilityai/stable-diffusion-xl-base-1.0 \
# 	--mission_tag rs-diffseg_potsdam\
# 	--use_timesteps 50 \
# 	--kl_threshold 0.1,0.01 \
# 	--lora_model_path ${ROOT}/output/train/deepglobe_SDXL_rs-diffseg_lora2/checkpoint-2500 \

python run_diffseg.py --task test --data_type rs --sd_category sdxl --segmentor RS-Diffseg \
	--data_root ${ROOT}/data/deepglobe/ \
	--outdir ${ROOT}/output/diffseg \
   --sd_path ${ROOT}/dataroot/models/stabilityai/stable-diffusion-xl-base-1.0 \
	--mission_tag rs-diffseg_round3\
	--use_timesteps 150 \
	--kl_threshold 0.1,0.01 \
# 	--lora_model_path ${ROOT}/diffusers-dev1/output/train/deepglobe_SDXL_rs-diffseg_lora2/checkpoint-2500 \

# python run_diffseg.py --task val --data_type rs --sd_category sdxl --segmentor RS-Diffseg \
# 	--data_root ${ROOT}/data/deepglobe/ \
# 	--outdir ${ROOT}/output/diffseg \
#     --sd_path ${ROOT}/dataroot/models/stabilityai/stable-diffusion-xl-base-1.0 \
# 	--mission_tag rs-diffseg_xsteptest \
# 	--use_timesteps 300,500 \
# 	--kl_threshold 0.1,0.01 \
# 	--lora_model_path ${ROOT}/output/train/deepglobe_SDXL_rs-diffseg_lora2/checkpoint-2500 \

# # sd1.5 rs-diffseg val
#  python run_diffseg.py --task val --data_type rs --sd_category sd1.5 --segmentor RS-Diffseg \
#  	--data_root ${ROOT}/data/love_urban/ \
#  	--outdir ${ROOT}/output/diffseg \
#      --sd_path ${ROOT}/dataroot/models/runwayml/stable-diffusion-v1-5 \
#  	--mission_tag rs-diffseg_sd1-5-love_urban \
#  	--use_timesteps 50 \
#  	--kl_threshold 0.1,0.01 \

# # sd1.5 rs-diffseg test
#  python run_diffseg.py --task test --data_type rs --sd_category sd1.5 --segmentor RS-Diffseg \
#  	--data_root ${ROOT}/data/deepglobe/ \
#  	--outdir ${ROOT}/output/diffseg \
#      --sd_path ${ROOT}/dataroot/models/runwayml/stable-diffusion-v1-5 \
#  	--mission_tag rs-diffseg_sd1-5-edge \
#  	--use_timesteps 300 \
#  	--kl_threshold 0.1,0.01 \