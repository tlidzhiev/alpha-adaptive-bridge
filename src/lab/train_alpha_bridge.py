import hydra
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from lab.dataset.utils import get_dataloaders
from lab.logger.base import BaseWriter
from lab.model.i2sb import build_alpha_adaptive_for_training
from lab.training.alpha_bridge_trainer import AlphaAdaptiveTrainer
from lab.utils.init import set_tf32, setup_saving_and_logging
from lab.utils.io import get_root


@hydra.main(
    version_base='1.3',
    config_path=str(get_root() / 'src/lab/configs'),
    config_name='train_alpha_bridge',
)
def main(config: DictConfig) -> None:
    """
    Train the model: instantiate everything from the config and run Trainer.

    Parameters
    ----------
    config : DictConfig
        Hydra experiment config.
    """
    set_tf32(config.trainer.use_tf32)

    mixed_precision = 'bf16' if config.trainer.use_bfloat16 else 'no'
    grad_accum_steps = int(config.trainer.grad_accum_steps)
    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=grad_accum_steps,
        cpu=(config.trainer.device == 'cpu'),
        dataloader_config=DataLoaderConfiguration(even_batches=False),
    )
    set_seed(config.trainer.seed, device_specific=True)
    device = accelerator.device

    writer: BaseWriter | None = None
    if accelerator.is_main_process:
        logger = setup_saving_and_logging(config)

        project_config = OmegaConf.to_container(config, resolve=True)
        writer = instantiate(config.writer, project_config)

        logger.info(f'Config:\n{OmegaConf.to_yaml(config, resolve=True)}')
        logger.info(
            f'Device: {device} | processes: {accelerator.num_processes} | '
            f'mixed_precision: {mixed_precision} | grad_accum: {grad_accum_steps}'
        )
    accelerator.wait_for_everyone()

    with accelerator.main_process_first():
        dataloaders, batch_transforms = get_dataloaders(config=config, device=str(device))

    lora_cfg = instantiate(config.lora, _convert_='all') if config.get('lora') is not None else None
    model, bridge, i2sb_cfg = build_alpha_adaptive_for_training(
        checkpoint_path=config.model.checkpoint_path,
        device=device,
        cond_x1=bool(config.model.get('cond_x1', True)),
        cond_alpha=bool(config.model.get('cond_alpha', True)),
        mask_cond_x1=bool(config.model.get('mask_cond_x1', False)),
        adaptive_variance=bool(config.model.get('adaptive_variance', True)),
        variance_gamma=float(config.model.get('variance_gamma', 2.0)),
        c_min=float(config.model.get('c_min', 0.0)),
        adaptive_endpoint=bool(config.model.get('adaptive_endpoint', True)),
        endpoint_tau=float(config.model.get('endpoint_tau', 0.6)),
        endpoint_power=float(config.model.get('endpoint_power', 2.0)),
        bg_gate=config.model.get('bg_gate', 'none'),
        gate_eps=float(config.model.get('gate_eps', config.model.get('mask_eps', 0.02))),
        gate_dilate=int(config.model.get('gate_dilate', 0)),
        opaque_dilate=int(config.model.get('opaque_dilate', 0)),
        opaque_dilate_tau=float(config.model.get('opaque_dilate_tau', 0.5)),
        gate_min=float(config.model.get('gate_min', 0.0)),
        sample_ot_ode=bool(config.model.get('sample_ot_ode', False)),
        ot_ode=config.model.get('ot_ode'),
        gradient_checkpointing=bool(config.trainer.gradient_checkpointing),
        lora_config=lora_cfg,
    )
    if accelerator.is_main_process:

        def _format_number(num: int) -> str:
            if abs(num) >= 1_000_000:
                return f'{num / 1_000_000:.2f}M'
            if abs(num) >= 1_000:
                return f'{num / 1_000:.2f}K'
            return str(num)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        pct = 100.0 * trainable / total if total else 0.0
        logger.info(
            f'Model ready (cond_x1={bool(i2sb_cfg["cond_x1"])}, '
            f'mask_cond_x1={bridge.mask_cond_x1}, '
            f'cond_alpha={bool(i2sb_cfg["cond_alpha"])}, '
            f'adaptive_var={bridge.adaptive_variance}, '
            f'adaptive_ep={bridge.adaptive_endpoint}, '
            f'bg_gate={bridge.bg_gate}, '
            f'opaque_dilate={bridge.opaque_dilate}, '
            f'sample_ot_ode={bridge.sample_ot_ode}, '
            f'lora={lora_cfg is not None}): '
            f'{_format_number(trainable)} / {_format_number(total)} trainable params ({pct:.2f}%)'
        )

    optimizer = instantiate(
        config.optimizer,
        params=[p for p in model.parameters() if p.requires_grad],
    )
    lr_scheduler = instantiate(
        config.lr_scheduler,
        optimizer=optimizer,
        num_training_steps=config.trainer.total_steps,
    )
    metrics = instantiate(config.metrics)
    if accelerator.is_main_process:
        logger.info(f'Optimizer:\n{optimizer}')
        logger.info(f'LR Scheduler: {lr_scheduler}')
        logger.info(f'Metrics: {metrics}')

    trainer = AlphaAdaptiveTrainer(
        config=config,
        accelerator=accelerator,
        dataloaders=dataloaders,
        model=model,
        bridge=bridge,
        i2sb_cfg=i2sb_cfg,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        metrics=metrics,
        batch_transforms=batch_transforms,
        writer=writer,
    )
    trainer.train()


if __name__ == '__main__':
    main()
