# TTI-Seg Training Monitoring Guide

## Quick Commands

### View Status
```bash
./quick_status.sh                    # One-time status check
watch -n 10 ./quick_status.sh        # Auto-refresh every 10s
./manage_training.sh                 # Interactive menu
```

### View Logs
```bash
./view_logs.sh                       # Filtered logs (recommended)
tail -f logs/train_*.log             # Full logs
grep -E "epoch|loss|mIoU" logs/train_*.log  # Metrics only
```

### GPU Monitoring
```bash
watch -n 2 nvidia-smi
watch -n 2 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader'
```

### Training Management
```bash
# Stop gracefully (saves checkpoint)
kill -SIGTERM $(pgrep -f train.py)

# Force stop (emergency only)
kill -SIGKILL $(pgrep -f train.py)

# Resume from checkpoint
python scripts/train.py [same args] ckpt_path=checkpoints/last.ckpt
```

## Expected Timeline

- Startup: 1-2 minutes
- First batch: 2-5 minutes
- First epoch: ~15-20 minutes
- 100 epochs: ~25-35 hours total

## Normal Behavior

✅ GPU util: 85-100%
✅ Mem per GPU: ~20-23 GB / 24 GB
✅ Temp: <80°C
✅ Speed: ~1-3 it/s
✅ Loss decreases over epochs
✅ Checkpoints saved per policy

## Troubleshooting

### Slow training
- Increase data.num_workers
- Check GPU utilization >80%

### OOM
- Reduce batch size (e.g., ++data.batch_size=12)
- Use grad accumulation (training.accumulate_grad_batches=2)

### No checkpoints
- Check disk space (df -h)
- Check logs for errors

### WandB offline
- wandb online
- wandb login

## WandB Dashboard

Your runs are under your WandB entity and project: tti-seg.

