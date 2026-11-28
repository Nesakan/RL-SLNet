import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from hybrid_slnet.models.slnet_backbone import SLNetBackbone
from hybrid_slnet.utils.data_factory import get_data_loader
from hybrid_slnet.utils.metrics import all_metrics


def train_backbone(args):
    device = torch.device('cuda' if torch.cuda.is_available() and args.use_gpu else 'cpu')
    print(f"[SLNet Backbone] Training on device: {device}")

    # Data loaders
    train_dataset, train_loader = get_data_loader(
        root_path=args.root_path,
        data_path=args.data_path,
        flag='train',
        batch_size=args.batch_size,
        basic_input=args.basic_input,
        pred_len=args.pred_len,
        missing_ratio=args.missing_ratio,
        buffer_len=args.buffer_len
    )

    val_dataset, val_loader = get_data_loader(
        root_path=args.root_path,
        data_path=args.data_path,
        flag='val',
        batch_size=args.batch_size,
        basic_input=args.basic_input,
        pred_len=args.pred_len,
        missing_ratio=args.missing_ratio,
        buffer_len=args.buffer_len
    )

    print(f"Dataset: {args.data_path} | Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    # Model definition
    model = SLNetBackbone(
        pred_len=args.pred_len,
        layer_num=args.layer_num,
        basic_input=args.basic_input,
        patch_size=args.patch_size,
        boundary=args.boundary,
        bins=args.bins,
        d_model=args.d_model,
        dropout=args.dropout
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    criterion_mse = nn.MSELoss()
    criterion_mae = nn.L1Loss()
    criterion_ce = nn.CrossEntropyLoss()

    best_val_loss = float('inf')
    os.makedirs(args.save_dir, exist_ok=True)
    best_ckpt_path = os.path.join(args.save_dir, f'slnet_backbone_{args.data_path}_pl{args.pred_len}_ms{args.missing_ratio}.pth')

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            input_x = batch['seq_full'].to(device)
            gt = batch['ground_truth'].to(device)

            optimizer.zero_grad()
            out = model(input_x, GT=gt)

            pred = out['pred']
            loss_mse = criterion_mse(pred, gt)
            loss_mae = criterion_mae(pred, gt)

            # Cross entropy loss on tokenized matching scores
            match_score = out['match_score_raw'].contiguous().view(-1, args.bins + 1)
            gt_quant = out['gt_quant'].contiguous().view(-1)
            loss_ce = criterion_ce(match_score, gt_quant)

            loss = loss_mse + loss_mae + args.lambda_ce * loss_ce
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        train_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        val_mses = []
        with torch.no_grad():
            for batch in val_loader:
                input_x = batch['seq_full'].to(device)
                gt = batch['ground_truth'].to(device)
                out = model(input_x)
                pred = out['pred']
                val_mses.append(criterion_mse(pred, gt).item())

        val_loss = np.mean(val_mses)
        print(f"Epoch [{epoch+1}/{args.epochs}] | Train Loss: {train_loss:.5f} | Val MSE: {val_loss:.5f} | Time: {time.time()-t0:.2f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"  >>> Best model saved to {best_ckpt_path} (Val MSE: {best_val_loss:.5f})")

    return best_ckpt_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, default='./SLNet/data/ETT/')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv')
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--basic_input', type=int, default=336)
    parser.add_argument('--buffer_len', type=int, default=2688)
    parser.add_argument('--layer_num', type=int, default=3)
    parser.add_argument('--patch_size', type=int, nargs='+', default=[6, 24, 168])
    parser.add_argument('--boundary', type=int, nargs='+', default=[48, 336])
    parser.add_argument('--bins', type=int, default=100)
    parser.add_argument('--d_model', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--lambda_ce', type=float, default=0.1)
    parser.add_argument('--learning_rate', type=float, default=0.0003)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--missing_ratio', type=float, default=0.30)
    parser.add_argument('--use_gpu', action='store_true', default=True)
    parser.add_argument('--save_dir', type=str, default='./checkpoints_hybrid')

    args = parser.parse_args()
    train_backbone(args)
