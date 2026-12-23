base_dir="./eval_dir_hifi_net"
mkdir -p ${base_dir}

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
torchrun  \
    --standalone    \
    --nnodes=1     \
    --nproc_per_node=7 \
./test.py \
    --model HiFi_Net \
    --hrnet_pretrain_path "./checkpoints/hifi_net/hrnet_w18_small_v2.pth" \
    --world_size 1 \
    --test_data_json "./test_datasets.json" \
    --checkpoint_path "./output_dir_hifi_net" \
    --test_batch_size 8 \
    --image_size 256 \
    --if_resizing \
    --output_dir ${base_dir}/ \
    --log_dir ${base_dir}/ \
    --num_workers 8 \
2> ${base_dir}/error.log 1>${base_dir}/logs.log
