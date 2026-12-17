base_dir="./eval_dir_hifi_net"
mkdir -p ${base_dir}

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
torchrun  \
    --standalone    \
    --nnodes=1     \
    --nproc_per_node=7 \
./test.py \
    --model HiFi_Net \
    --world_size 1 \
    --test_data_json "./test_datasets.json" \
    --checkpoint_path "./output_dir_hifi_net" \
    --test_batch_size 2 \
    --image_size 512 \
    --if_resizing \
    --output_dir ${base_dir}/ \
    --log_dir ${base_dir}/ \
    --num_workers 8 \
2> ${base_dir}/error.log 1>${base_dir}/logs.log
