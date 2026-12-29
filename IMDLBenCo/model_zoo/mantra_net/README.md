Download `MantraNetv4.pt` from [ManTraNet-pytorch](https://github.com/RonyAbecidan/ManTraNet-pytorch)
and the [checkpoint conversion script](https://github.com/scu-zjz/IMDLBenCo/blob/main/IMDLBenCo/model_zoo/mantra_net/modify_weights.py).

Set `weight_path` and `new_weight_path` in `modify_weights.py` to your local input and output paths.
Create the output directory and run `python modify_weights.py`. After `benco init model_zoo`,
set `--checkpoint_path` in `runs/demo_test_mantra_net.sh` to that directory.
