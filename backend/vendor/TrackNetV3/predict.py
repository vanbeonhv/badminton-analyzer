import os
import argparse
import contextlib
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from test import predict_location, get_ensemble_weight, generate_inpaint_mask
from dataset import Shuttlecock_Trajectory_Dataset, Video_IterableDataset
from utils.general import *


def _bw_progress(phase, done, total):
    """[BW patch] In tiến độ cho backend đọc (dòng 'BWPROGRESS <phase> <done> <total>')."""
    if total <= 0:
        return
    if done == total or done == 1 or done % max(1, total // 200) == 0:
        # "\n" đầu: tách khỏi thanh tqdm (stderr) đang nằm dở trên cùng dòng
        print(f"\nBWPROGRESS {phase} {done} {total}", flush=True)


def _bw_info(event, **extra):
    """[BW patch] Thiết bị và VRAM cho backend log (dòng 'BWINFO {json}', chỉ ASCII)."""
    import json
    info = {"event": event, "device": device.type, **extra}
    if device.type == "cuda":
        gb = 1024 ** 3
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / gb, 2)
        if event == "end":
            # reserved (không phải allocated): phần bộ nhớ allocator thật sự giữ trên GPU
            info["vram_peak_gb"] = round(torch.cuda.max_memory_reserved(0) / gb, 2)
    print("\nBWINFO " + json.dumps(info, ensure_ascii=True), flush=True)


def _prep_frames(frame_list):
    """[BW patch] Resize mỗi frame ĐÚNG 1 lần về (WIDTH, HEIGHT) + BGR->RGB.
    Bản gốc resize lại 8 lần/mẫu trong 16 worker (mỗi worker copy cả video) => CPU nghẽn, GPU rảnh."""
    import cv2
    return np.stack([cv2.resize(f, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)[:, :, ::-1] for f in frame_list])


def _read_resized_frames(video_file):
    """[BW patch] Đọc video và resize từng frame ngay về (HEIGHT, WIDTH, 3) uint8 RGB, không giữ ảnh gốc trong RAM."""
    import cv2
    cap = cv2.VideoCapture(video_file)
    frames = []
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(f, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)[:, :, ::-1])
    finally:
        cap.release()
    if not frames:
        return np.empty((0, HEIGHT, WIDTH, 3), dtype=np.uint8)
    return np.stack(frames)


def _torch_load(path, map_location):
    """[BW patch] Cho phép nạp checkpoint TrackNetV3 trên PyTorch >= 2.6 mà không cần chạy lại subprocess."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _autocast(dev, enabled):
    """[BW patch] Bật FP16 trên CUDA để giảm ~40-50% VRAM và tăng tốc trên GPU bộ nhớ băng thông hẹp."""
    if enabled and dev.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _to_input_tensor(x, dev):
    """[BW patch] Chuyển batch (uint8 0..255 hoặc float 0..1) sang float32 [0, 1] trên thiết bị."""
    if x.dtype == torch.uint8:
        return x.to(dev, non_blocking=True).float().div_(255.0)
    return x.to(dev, dtype=torch.float32, non_blocking=True)

# -----------------------------------------------------------------------------
# PyTorch inference device
# -----------------------------------------------------------------------------
#
# TrackNetV3 originally assumes an NVIDIA GPU and uses CUDA directly.
# Select the best available PyTorch backend so inference can also run on
# Apple Silicon through MPS, while preserving CUDA and CPU support.
# -----------------------------------------------------------------------------
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Using PyTorch device: {device}")


def predict(indices, y_pred=None, c_pred=None, img_scaler=(1, 1)):
    """ Predict coordinates from heatmap or inpainted coordinates. 

        Args:
            indices (torch.Tensor): indices of input sequence with shape (N, L, 2)
            y_pred (torch.Tensor, optional): predicted heatmap sequence with shape (N, L, H, W)
            c_pred (torch.Tensor, optional): predicted inpainted coordinates sequence with shape (N, L, 2)
            img_scaler (Tuple): image scaler (w_scaler, h_scaler)

        Returns:
            pred_dict (Dict): dictionary of predicted coordinates
                Format: {'Frame':[], 'X':[], 'Y':[], 'Visibility':[]}
    """

    pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[]}

    batch_size, seq_len = indices.shape[0], indices.shape[1]
    indices = indices.detach().cpu().numpy()if torch.is_tensor(indices) else indices.numpy()
    
    # Transform input for heatmap prediction
    if y_pred is not None:
        y_pred = y_pred > 0.5
        y_pred = y_pred.detach().cpu().numpy() if torch.is_tensor(y_pred) else y_pred
        y_pred = to_img_format(y_pred) # (N, L, H, W)
    
    # Transform input for coordinate prediction
    if c_pred is not None:
        c_pred = c_pred.detach().cpu().numpy() if torch.is_tensor(c_pred) else c_pred

    prev_f_i = -1
    for n in range(batch_size):
        for f in range(seq_len):
            f_i = indices[n][f][1]
            if f_i != prev_f_i:
                if c_pred is not None:
                    # Predict from coordinate
                    c_p = c_pred[n][f]
                    cx_pred, cy_pred = int(c_p[0] * WIDTH * img_scaler[0]), int(c_p[1] * HEIGHT* img_scaler[1]) 
                elif y_pred is not None:
                    # Predict from heatmap
                    y_p = y_pred[n][f]
                    bbox_pred = predict_location(to_img(y_p))
                    cx_pred, cy_pred = int(bbox_pred[0]+bbox_pred[2]/2), int(bbox_pred[1]+bbox_pred[3]/2)
                    cx_pred, cy_pred = int(cx_pred*img_scaler[0]), int(cy_pred*img_scaler[1])
                else:
                    raise ValueError('Invalid input')
                vis_pred = 0 if cx_pred == 0 and cy_pred == 0 else 1
                pred_dict['Frame'].append(int(f_i))
                pred_dict['X'].append(cx_pred)
                pred_dict['Y'].append(cy_pred)
                pred_dict['Visibility'].append(vis_pred)
                prev_f_i = f_i
            else:
                break
    
    return pred_dict    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_file', type=str, help='file path of the video')
    parser.add_argument('--tracknet_file', type=str, help='file path of the TrackNet model checkpoint')
    parser.add_argument('--inpaintnet_file', type=str, default='', help='file path of the InpaintNet model checkpoint')
    parser.add_argument('--batch_size', type=int, default=16, help='batch size for inference')
    parser.add_argument('--eval_mode', type=str, default='weight', choices=['nonoverlap', 'average', 'weight'], help='evaluation mode')
    parser.add_argument('--max_sample_num', type=int, default=1800, help='maximum number of frames to sample for generating median image')
    parser.add_argument('--video_range', type=lambda splits: [int(s) for s in splits.split(',')], default=None, help='range of start second and end second of the video for generating median image')
    parser.add_argument('--save_dir', type=str, default='pred_result', help='directory to save the prediction result')
    parser.add_argument('--large_video', action='store_true', default=False, help='whether to process large video')
    parser.add_argument('--output_video', action='store_true', default=False, help='whether to output video with predicted trajectory')
    parser.add_argument('--traj_len', type=int, default=8, help='length of trajectory to draw on video')
    parser.add_argument('--amp', action='store_true', default=False, help='[BW] run TrackNet in fp16 autocast')
    parser.add_argument('--cudnn_benchmark', action='store_true', default=False, help='[BW] cudnn autotune')
    args = parser.parse_args()
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True

    num_workers = args.batch_size if args.batch_size <= 16 else 16
    video_file = args.video_file
    video_name = video_file.split('/')[-1][:-4]
    video_range = args.video_range if args.video_range else None
    large_video = args.large_video
    out_csv_file = os.path.join(args.save_dir, f'{video_name}_ball.csv')
    out_video_file = os.path.join(args.save_dir, f'{video_name}.mp4')

    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    use_fp16 = (device.type == "cuda") and (args.amp or os.environ.get("BW_TRACKNET_FP16", "1") != "0")
    _bw_info("start", batch=args.batch_size, fp16=use_fp16)
    
    # Load model
    # Load checkpoint tensors onto the selected inference device.
    # This allows CUDA-trained checkpoints to be restored on MPS or CPU systems.
    tracknet_ckpt = _torch_load(
        args.tracknet_file,
        map_location=device
    )
    tracknet_seq_len = tracknet_ckpt['param_dict']['seq_len']
    bg_mode = tracknet_ckpt['param_dict']['bg_mode']
    tracknet = get_model('TrackNet', tracknet_seq_len, bg_mode).to(device)
    tracknet.load_state_dict(tracknet_ckpt['model'])

    if args.inpaintnet_file:
        inpaintnet_ckpt = _torch_load(
            args.inpaintnet_file,
            map_location=device
        )
        inpaintnet_seq_len = inpaintnet_ckpt['param_dict']['seq_len']
        inpaintnet = get_model('InpaintNet').to(device)
        inpaintnet.load_state_dict(inpaintnet_ckpt['model'])
    else:
        inpaintnet = None

    cap = cv2.VideoCapture(args.video_file)
    w, h = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    w_scaler, h_scaler = w / WIDTH, h / HEIGHT
    img_scaler = (w_scaler, h_scaler)

    tracknet_pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[], 'Inpaint_Mask':[],
                        'Img_scaler': (w_scaler, h_scaler), 'Img_shape': (w, h)}

    # Test on TrackNet
    tracknet.eval()
    seq_len = tracknet_seq_len
    pin = device.type == "cuda"
    checked_fp16 = False
    if args.eval_mode == 'nonoverlap':
        # Create dataset with non-overlap sampling
        if large_video:
            dataset = Video_IterableDataset(video_file, seq_len=seq_len, sliding_step=seq_len, bg_mode=bg_mode, 
                                            max_sample_num=args.max_sample_num, video_range=video_range)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, pin_memory=pin)
            print(f'Video length: {dataset.video_len}')
        else:
            # Sample all frames from video (resize streaming to avoid holding full-res frames in RAM)
            frame_arr = _read_resized_frames(args.video_file)
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=seq_len, data_mode='heatmap', bg_mode=bg_mode,
                                                 frame_arr=frame_arr, padding=True, return_uint8=True)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False, pin_memory=pin)

        for step, (i, x) in enumerate(tqdm(data_loader)):
            _bw_progress("tracknet", step + 1, len(data_loader))
            x = _to_input_tensor(x, device)
            with torch.no_grad():
                with _autocast(device, use_fp16):
                    y_pred = tracknet(x)
                if use_fp16 and not checked_fp16:
                    checked_fp16 = True
                    if torch.isnan(y_pred).any():
                        use_fp16 = False
                        _bw_info("fp16_fallback")
                        y_pred = tracknet(x)
                y_mask = (y_pred > 0.5).cpu().numpy()
            
            # Predict
            tmp_pred = predict(i, y_pred=y_mask, img_scaler=img_scaler)
            for key in tmp_pred.keys():
                tracknet_pred_dict[key].extend(tmp_pred[key])
    else:
        # Create dataset with overlap sampling for temporal ensemble
        if large_video:
            dataset = Video_IterableDataset(video_file, seq_len=seq_len, sliding_step=1, bg_mode=bg_mode,
                                            max_sample_num=args.max_sample_num, video_range=video_range)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, pin_memory=pin)
            video_len = dataset.video_len
            print(f'Video length: {video_len}')
            
        else:
            # Sample all frames from video (resize streaming to avoid holding full-res frames in RAM)
            frame_arr = _read_resized_frames(args.video_file)
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=1, data_mode='heatmap', bg_mode=bg_mode,
                                                 frame_arr=frame_arr, return_uint8=True)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False, pin_memory=pin)
            video_len = len(frame_arr)
        
        # Init prediction buffer params on device (avoid float32 PCIe transfer & O(B^2) CPU torch.cat)
        num_sample, sample_count = video_len-seq_len+1, 0
        buffer_size = seq_len - 1
        batch_i = torch.arange(seq_len, device=device) # [0, 1, 2, 3, 4, 5, 6, 7]
        frame_i = torch.arange(seq_len-1, -1, -1, device=device) # [7, 6, 5, 4, 3, 2, 1, 0]
        y_pred_buffer = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32, device=device)
        weight = get_ensemble_weight(seq_len, args.eval_mode).to(device)
        for step, (i, x) in enumerate(tqdm(data_loader)):
            _bw_progress("tracknet", step + 1, len(data_loader))
            x = _to_input_tensor(x, device)
            b_size, seq_len = i.shape[0], i.shape[1]
            with torch.no_grad():
                with _autocast(device, use_fp16):
                    y_pred = tracknet(x)
                if use_fp16 and not checked_fp16:
                    checked_fp16 = True
                    if torch.isnan(y_pred).any():
                        use_fp16 = False
                        _bw_info("fp16_fallback")
                        y_pred = tracknet(x)
                y_pred = y_pred.float()

                y_pred_buffer = torch.cat((y_pred_buffer, y_pred), dim=0)
                out_i = []
                out_masks = []

                for b in range(b_size):
                    if sample_count < buffer_size:
                        # Incomplete buffer
                        ens = y_pred_buffer[batch_i+b, frame_i].sum(0) / (sample_count+1)
                    else:
                        # General case
                        ens = (y_pred_buffer[batch_i+b, frame_i] * weight[:, None, None]).sum(0)
                    
                    out_i.append(i[b, 0])
                    out_masks.append(ens > 0.5)
                    sample_count += 1

                    if sample_count == num_sample:
                        # Last batch
                        y_zero_pad = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32, device=device)
                        y_pred_buffer = torch.cat((y_pred_buffer, y_zero_pad), dim=0)

                        for f in range(1, seq_len):
                            # Last input sequence
                            ens = y_pred_buffer[batch_i+b+f, frame_i].sum(0) / (seq_len-f)
                            out_i.append(i[-1, f])
                            out_masks.append(ens > 0.5)

                ensemble_i = torch.stack(out_i, dim=0).unsqueeze(1)
                ensemble_mask = torch.stack(out_masks, dim=0).unsqueeze(1).cpu().numpy()

                # Update buffer, keep last predictions for ensemble in next iteration
                y_pred_buffer = y_pred_buffer[-buffer_size:].detach()

            # Predict
            tmp_pred = predict(ensemble_i, y_pred=ensemble_mask, img_scaler=img_scaler)
            for key in tmp_pred.keys():
                tracknet_pred_dict[key].extend(tmp_pred[key])

    #assert video_len == len(tracknet_pred_dict['Frame']), 'Prediction length mismatch'
    # Test on TrackNetV3 (TrackNet + InpaintNet)
    if inpaintnet is not None:
        inpaintnet.eval()
        seq_len = inpaintnet_seq_len
        tracknet_pred_dict['Inpaint_Mask'] = generate_inpaint_mask(tracknet_pred_dict, th_h=h*0.05)
        inpaint_pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[]}

        if args.eval_mode == 'nonoverlap':
            # Create dataset with non-overlap sampling
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=seq_len, data_mode='coordinate', pred_dict=tracknet_pred_dict, padding=True)
            # [BW patch] num_workers=0: InpaintNet data is tiny (8x2 floats), spawning 8-16 workers on Windows wastes 15-30s
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)

            for step, (i, coor_pred, inpaint_mask) in enumerate(tqdm(data_loader)):
                _bw_progress("inpaint", step + 1, len(data_loader))
                coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
                with torch.no_grad():
                    coor_inpaint = inpaintnet(coor_pred.to(device), inpaint_mask.to(device)).detach().cpu()
                    coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1-inpaint_mask) # replace predicted coordinates with inpainted coordinates
                
                # Thresholding
                th_mask = ((coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH))
                coor_inpaint[th_mask] = 0.
                
                # Predict
                tmp_pred = predict(i, c_pred=coor_inpaint, img_scaler=img_scaler)
                for key in tmp_pred.keys():
                    inpaint_pred_dict[key].extend(tmp_pred[key])
                
        else:
            # Create dataset with overlap sampling for temporal ensemble
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=1, data_mode='coordinate', pred_dict=tracknet_pred_dict)
            # [BW patch] num_workers=0: avoid Windows spawn overhead for tiny coordinate arrays
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)
            weight = get_ensemble_weight(seq_len, args.eval_mode)

            # Init buffer params
            num_sample, sample_count = len(dataset), 0
            buffer_size = seq_len - 1
            batch_i = torch.arange(seq_len) # [0, 1, 2, 3, 4, 5, 6, 7]
            frame_i = torch.arange(seq_len-1, -1, -1) # [7, 6, 5, 4, 3, 2, 1, 0]
            coor_inpaint_buffer = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)
            
            for step, (i, coor_pred, inpaint_mask) in enumerate(tqdm(data_loader)):
                _bw_progress("inpaint", step + 1, len(data_loader))
                coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
                b_size = i.shape[0]
                with torch.no_grad():
                    coor_inpaint = inpaintnet(coor_pred.to(device), inpaint_mask.to(device)).detach().cpu()
                    coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1-inpaint_mask)
                
                # Thresholding
                th_mask = ((coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH))
                coor_inpaint[th_mask] = 0.

                coor_inpaint_buffer = torch.cat((coor_inpaint_buffer, coor_inpaint), dim=0)
                out_i = []
                out_coor = []
                
                for b in range(b_size):
                    if sample_count < buffer_size:
                        # Incomplete buffer
                        ci = coor_inpaint_buffer[batch_i+b, frame_i].sum(0) / (sample_count+1)
                    else:
                        # General case
                        ci = (coor_inpaint_buffer[batch_i+b, frame_i] * weight[:, None]).sum(0)
                    
                    out_i.append(i[b, 0])
                    out_coor.append(ci)
                    sample_count += 1

                    if sample_count == num_sample:
                        # Last input sequence
                        coor_zero_pad = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)
                        coor_inpaint_buffer = torch.cat((coor_inpaint_buffer, coor_zero_pad), dim=0)
                        
                        for f in range(1, seq_len):
                            ci = coor_inpaint_buffer[batch_i+b+f, frame_i].sum(0) / (seq_len-f)
                            out_i.append(i[-1, f])
                            out_coor.append(ci)

                ensemble_i = torch.stack(out_i, dim=0).unsqueeze(1)
                ensemble_coor_inpaint = torch.stack(out_coor, dim=0).unsqueeze(1)

                # Thresholding
                th_mask = ((ensemble_coor_inpaint[:, :, 0] < COOR_TH) & (ensemble_coor_inpaint[:, :, 1] < COOR_TH))
                ensemble_coor_inpaint[th_mask] = 0.

                # Predict
                tmp_pred = predict(ensemble_i, c_pred=ensemble_coor_inpaint, img_scaler=img_scaler)
                for key in tmp_pred.keys():
                    inpaint_pred_dict[key].extend(tmp_pred[key])
                
                # Update buffer, keep last predictions for ensemble in next iteration
                coor_inpaint_buffer = coor_inpaint_buffer[-buffer_size:]
        

    # Write csv file
    pred_dict = inpaint_pred_dict if inpaintnet is not None else tracknet_pred_dict
    write_pred_csv(pred_dict, save_file=out_csv_file)

    # Write video with predicted coordinates
    if args.output_video:
        write_pred_video(video_file, pred_dict, save_file=out_video_file, traj_len=args.traj_len)

    _bw_info("end")
    print('Done.')