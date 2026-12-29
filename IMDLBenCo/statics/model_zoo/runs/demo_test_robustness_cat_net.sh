base_dir="./robust_dir"
mkdir -p ${base_dir}

CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun  \
    --standalone    \
    --nnodes=1     \
    --nproc_per_node=4 \
./test_robust.py \
    --model Cat_Net \
    --world_size 1 \
    --test_data_path "<your own path>/CASIA1.0" \
    --checkpoint_path "<your own path>/checkpoint-44.pth" \
    --test_batch_size 2 \
    --image_size 512 \
    --if_resizing \
    --cfg_file "./configs/CAT_full.yaml" \
    --output_dir ${base_dir}/ \
    --log_dir ${base_dir}/ \
2> ${base_dir}/error.log 1>${base_dir}/logs.log