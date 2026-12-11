Before getting started with this section, please make sure you have read the documentation on [setup](setup.md) and [preprocessing](preprocessing.md).


### Training

Training is fully configured via a YAML config file and a CLI powered by [pytorch lightning](https://pytorch-lightning.readthedocs.io/en/latest/cli/lightning_cli.html#lightning-cli).
This allows you control all aspects of the training from config or directly via command line arguments.

The configuration is split into two parts.
The [`base.yaml`](https://gitlab.cern.ch/aft/algorithms/salt/-/blob/main/salt/configs/base.yaml) config contains model-independent information like the input file paths and batch size.
This config is used by default for all trainings without you having to explicitly specify it.
Meanwhile the model configs, for example [`GN2.yaml`](https://gitlab.cern.ch/aft/algorithms/salt/-/blob/main/salt/configs/GN2/GN2.yaml) contain a full description of a specific model, including a list of input variables used.
You can start a training for a given model by providing it as an argument to the `main.py` python script, which is also exposed through the command `salt`.

```bash
salt fit --config configs/GN2/GN2.yaml
```

The subcommand `fit` specifies you want to train the model, rather than [evaluate](evaluation.md) it.
It's possible to specify more than one configuration file, for example to override the values set in [`base.yaml`](https://gitlab.cern.ch/aft/algorithms/salt/-/blob/main/salt/configs/base.yaml).
The CLI will merge them [automatically](https://pytorch-lightning.readthedocs.io/en/latest/cli/lightning_cli_advanced.html#compose-yaml-files).

??? info "Running a test training"

    To test the training script you can run use the `--trainer.fast_dev_run` flag
    which will run over a small number of training and validation batches and then
    exit.

    ```bash
    salt fit --config configs/GN2/GN2.yaml --trainer.fast_dev_run 2
    ```

    Logging and checkpoint are suppressed when using this flag.


#### Using the CLI

You can also configure the training directly through CLI arguments.
For a full list of available arguments run

```bash
salt fit --help
```

In addition to the config-derived arguments, salt provides a few flags of its own:

- `-n`, `--name`: name for the training run (default `salt`), used for the log directory and the output names of the trained model.
- `-f`, `--force`: run with uncommitted changes, see [reproducibility][commit-hashes-tags].
- `-t`, `--tag`: push a tag of the current code, see [reproducibility][commit-hashes-tags].
- `--compile`: compile the model to speed up training, see [compiled models][compiled-models].
- `-oc`, `--overwrite_config`: overwrite an existing saved config in the output directory.
- `-ls`, `--log_suffix`: appended to the model name to build the log directory name, instead of the default timestamp.


#### Choosing GPUs

By default the config will try to use the first available GPU, but
you can specify which ones to use with the `--trainer.devices` flag.
Take a look [here](https://pytorch-lightning.readthedocs.io/en/latest/accelerators/gpu_basic.html#train-on-multiple-gpus) to learn more about the different ways you can specify which GPUs to use.

??? warning "Check GPU usage before starting training"

    You should check with `nvidia-smi` that any GPUs you use are not in use by some other user before starting training.

#### Resuming Training

Model checkpoints are saved in timestamped directories under `logs/`.
These directories also get a copy of the fully merged training config (`config.yaml`), and a copy of the norm dict.
To resume a training, point to a previously saved config and a `.ckpt` checkpoint file by using the `--ckpt_path` argument.

```bash
salt fit --config logs/run/config.yaml --ckpt_path path/to/checkpoint.ckpt
```

The full training state, including the state of the optimiser, is resumed.
The logs for the resumed training will be saved in a new directory, but the epoch count will continue from
where it left off.

The state of the learning rate scheduler is resumed as well, so changes to `model.optimizer_config` or `model.lrs_config`, including a different `class_path`, do not take effect when resuming.
For example, a [`OneCycleLR`](https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.OneCycleLR.html) schedule keeps the total number of steps it was set up with, so a resumed training cannot run past the original `--trainer.max_epochs`.

### Reproducibility

Reproducibility of tagger trainings is very important.
The following features try to ensure reproducibility without too much overhead.

#### Commit Hashes & Tags

When training, the framework will complain if you have any uncommitted changes.
You can override this by setting the `--force` flag, but you should only do so if you are sure that preserving your training configuration is not necessary.
The commit hash used for the training is saved in the `metadata.yaml` for the training run.

Additionally, you can create and push a tag of the current state using the `--tag` argument.
This will push a tag to your personal fork of the repo.
The tag name is the same as the output directory name, which is generated automatically by the framework.

??? warning "Using `--force` will prevent a tag from being created and pushed"

    Try and avoid using `--force` if you can, as it hampers reproducibility.


#### Random Seeds

Training runs are reproducible thanks to the `--seed_everything` flag,
which is already set for you in the [`base.yaml`](https://gitlab.cern.ch/aft/algorithms/salt/-/blob/main/salt/configs/base.yaml) config.
The flat seeds all random number generators used in the training.
This means for example that weight initialisation and data shuffling happen in a deterministic way.

??? info "Stochastic operations can still lead to divergences between training runs"

    For more info take a look [here](https://pytorch.org/docs/stable/notes/randomness.html).



### Dataloading

Objects are loaded in weakly shuffled batches from the training file.
This is much more efficient than randomly accessing individual entries, which would be prohibitively slow.

Some other dataloading considerations are discussed below.

#### Worker Counts

During training, data is loaded using worker processes.
The number of workers used is specified by `data.num_workers`.
Increasing the worker count will speed up training until you max out your GPUs processing capabilities.
Test different counts to find the optimal value, or just set this to the number of CPUs on your machine.

??? info "Maximum worker counts"

    You can find out the number of CPUs available on your machine by running

    ```bash
    cat /proc/cpuinfo | awk '/^processor/{print $3}' | tail -1
    ```

    You should not use more workers than this.
    If your worker count is low enough to bottleneck the dataloading, Lightning will suggest a higher value at the start of training.

#### Dataloader Tuning

A few more keys in the `data` config control the dataloader behaviour:

- `pin_memory` (default `True`): use pinned host memory for faster CPU-to-GPU transfers.
- `persistent_workers` (default `True`): keep worker processes alive between epochs to avoid re-spawning them.
- `prefetch_factor` (default `2`): number of batches prefetched by each worker.
- `multiprocessing_context` (default `None`, i.e. the PyTorch default): start method for the worker processes, one of `fork`, `spawn` or `forkserver`. Using `spawn` can make parallel HDF5 reads more robust by preventing file handles from being inherited across processes, which is particularly relevant for DDP trainings on Linux, at the cost of a slightly slower worker startup.

#### Fast Disk Access

Most HPC systems will have dedicated fast storage.
Loading training data from these drives can significantly improve training times.
To temporarily copy training files into a target directory before training, use the
`--data.move_files_temp=/temp/path/` flag.

If you have enough RAM, you can load the training data into shared memory before starting training by setting `move_files_temp` to a path under `/dev/shm/<username>`.

??? warning "Ensure temporary files are removed"

    The code will try to remove the temporary files when the training is complete, but if the training is interrupted this may not happen.
    You should double check whether you need to manually remove the temporary files to avoid clogging up your system's RAM.



### Batch systems

#### HTCondor Batch

Those at institutions with HTCondor managed GPU batch queues can submit training jobs using

```bash
python submit/submit_htcondor.py --config configs/GN2/GN2.yaml
```

It is required to pass the path to the configuration file via the `--config` argument.
Further, it is possible to specify the environment in which the job will run with `-e` / `--environment`.
This depends how you installed salt and can either be a `local` environment, a `conda` environment
(which is assumed to be in the `salt/conda` directory) or a `singularity` container.

By default, all job jobmission files and batch logs will be stored in the `condor` directory
which is created upon job submission.

Running multiple trainings in parallel is possible by specifying different names for the jobs using the `-t` / `--tag` argument.

The job parameters such as memory requirements, number of GPUs and CPUs requested have to be modified in the file `submit/submit_htcondor.py`.

#### Slurm Batch

Those at institutions with Slurm managed GPU batch queues can submit training jobs using a very similar script.

All options described above for HTCondor and more (CPUs, GPUs, etc) are available as command line arguments. 

```bash
python submit/submit_slurm.py --config configs/GN2/GN2.yaml --tag test_salt --account MY-ACCOUNT --nodes 1 --gpus_per_node 2
```

Where arguments need to agree between Slurm and Pytorch Lightning, such as ntasks-per-node for Slurm and trainer.devices for Lightning, this is handled by the script.

Lightning has the ability to requeue a job if it is killed by Slurm for exceeding the system walltime. The training state is saved in a checkpoint and loaded when the new job begins. submit_slurm.py creates a single log directory holding the checkpoints for the original and any requeue-d jobs (in the below example GN2_my_requeue_job).

```bash
python submit/submit_slurm.py --config configs/GN2/GN2.yaml --requeue --salt_log_suffix=my_requeue_job --signal=SIGUSR1@90
```

There are many options for both Slurm and Salt, not all of which are explicitly handled but which should be available to a user if needed. To access these you can add `slurm.` (for Slurm) or `config.` (for Salt) to the beginning of an argument and it will be converted into a valid argument. Note that the "=" should be used in this case instead of a space.

```bash
python submit/submit_slurm.py --config configs/GN2/GN2.yaml --tag test_salt --account MY-ACCOUNT --nodes 1 --gpus_per_node 2 --config.trainer.max_epochs=1 --slurm.dependency=afterok:1111111 
```

The submit/submit_slurm.py script itself can also be modified if necessary.

There is also an older submit/submit_slurm.sh bash script that is kept around for compatibility. Users are strongly encouraged to use the python script.

??? info "Cleaning up after interruption"

    If training is interrupted, you can be left with floating worker processes on the node which can clog things up for other users.
    You should check for this after running training jobs which are cancelled or fail.
    To do so, `srun` into the affected node using

    ```bash
    srun --pty --cpus-per-task 2 -w compute-gpu-0-3 -p GPU bash
    ```

    and then kill any remaining running python processes using

    ```bash
    pkill -u <username> -f salt -e
    ```


## Troubleshooting

If you encounter issues, as a first step you should try pulling the latest updates from `main` to see if your problem has been resolved.
If you need more help you can post on [mattermost](https://mattermost.web.cern.ch/aft-algs/channels/gnns).

### Slow Training

This section contains some suggestions for speeding up trainings.
Some external advice can be found [here](https://lightning.ai/docs/pytorch/stable/advanced/speed.html) and [here](https://lightning.ai/docs/pytorch/stable/levels/intermediate_level_13.html).

If you are not producing a "final" version of your model (i.e. with maximum possible performance), but instead are running some studies, you should consider the following:

- Limit the training statistics (e.g. 20M samples)
- Reduce the number of epochs you train for (e.g. 20 epochs)
- Remove any auxiliary tasks
- [Compile the model][compiled-models]

Other things you can always do:

- Use bfloat16 precision
- Use the flash attention backend for the [`Transformer` class](https://gitlab.cern.ch/aft/algorithms/salt/-/blob/main/salt/models/transformer.py)
- Use the maximum possible [batch size](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.BatchSizeFinder.html)
- Increase your effective batch size by [accumulating gradients](https://lightning.ai/docs/pytorch/stable/advanced/training_tricks.html#accumulate-gradients)
- Ensure you have enough [workers for dataloading](worker-counts)
- Use newer GPUs if possible
- Use [multiple GPUs][choosing-gpus]
- Reduce the size of the model (in particular the number of layers)

### Confusing Errors

You might see confusing/cryptic errors when running on the GPU, for example

```
../aten/src/ATen/native/cuda/NLLLoss2d.cu:103: nll_loss2d_forward_kernel: block: [377,0,0], thread: [13,0,0] Assertion `t >= 0 && t < n_classes` failed.
```

Often, if you instead run on the CPU you will get a much more helpful error message.
Use `--trainer.accelerator=cpu` to run on the CPU instead of the GPU.


### NaNs

Salt will automatically check:

- That there are no `nan` inputs (see [salt.data.SaltDataset][salt.data.SaltDataset])
- That your normalisation paramters are finite in (see [salt.models.InputNorm][salt.models.InputNorm])

You may still encounter `nan` values in your outputs and losses.
Here are some mitigation strategies you can try:

- Make sure you have pulled the latest changes from `main`.
- Make doubly sure that your inputs are finite, even apply applying normalisation.
- Ensure you don't have unexpected non-finite labels.
- Try lowering `max_lr` in `model.lrs_config.init_args`.
- If you apply very large loss weights in your task configs, these might contribute to large gradients, so you can try removing any loss weights provided to your [Tasks][salt.models.TaskBase].
- Check your training precision: if you have done the above and still have problems, you can try  `--trainer.precision=32` or `--trainer.precision=bf16-mixed`. See [here](https://lightning.ai/docs/pytorch/stable/common/trainer.html#precision) for more info. 
- If single inputs have extreme outliers after normalisation, clamp them (see [Clamping Normalised Inputs](configuration.md#clamping-normalised-inputs)).
- Apply gradient clipping to negate the effects of exploding gradients. See [here] for more info.
- Auto detect gradient anomalies. See [here](https://lightning.ai/docs/pytorch/stable/debug/debugging_intermediate.html#detect-autograd-anomalies) for more info.
- If you are running on multiple GPUs, try running on a single GPU with `--trainer.devices=1`
