import os
from time import strftime, localtime
import numpy as np
from utils import get_msg_mgr, mkdir

from .metric import mean_iou, cuda_dist, compute_ACC_mAP, evaluate_rank, evaluate_many
from .re_rank import re_ranking

import csv
import json
from pathlib import Path
from .csczed_error_export import CSCZEDErrorExport
def _to_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "item"):
        value = value.item()
    return str(value)


def save_prediction_records(records, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not records:
        raise RuntimeError("No CL/NT prediction records were generated.")

    with save_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
def de_diag(acc, each_angle=False):
    # Exclude identical-view cases
    dividend = acc.shape[1] - 1.
    result = np.sum(acc - np.diag(np.diag(acc)), 1) / dividend
    if not each_angle:
        result = np.mean(result)
    return result


def cross_view_gallery_evaluation(feature, label, seq_type, view, dataset, metric):
    '''More details can be found: More details can be found in
        [A Comprehensive Study on the Evaluation of Silhouette-based Gait Recognition](https://ieeexplore.ieee.org/document/9928336).
    '''
    probe_seq_dict = {'CASIA-B': {'NM': ['nm-01'], 'BG': ['bg-01'], 'CL': ['cl-01']},
                      'OUMVLP': {'NM': ['00']}}

    gallery_seq_dict = {'CASIA-B': ['nm-02', 'bg-02', 'cl-02'],
                        'OUMVLP': ['01']}

    msg_mgr = get_msg_mgr()
    acc = {}
    mean_ap = {}
    view_list = sorted(np.unique(view))
    for (type_, probe_seq) in probe_seq_dict[dataset].items():
        acc[type_] = np.zeros(len(view_list)) - 1.
        mean_ap[type_] = np.zeros(len(view_list)) - 1.
        for (v1, probe_view) in enumerate(view_list):
            pseq_mask = np.isin(seq_type, probe_seq) & np.isin(
                view, probe_view)
            probe_x = feature[pseq_mask, :]
            probe_y = label[pseq_mask]
            gseq_mask = np.isin(seq_type, gallery_seq_dict[dataset])
            gallery_y = label[gseq_mask]
            gallery_x = feature[gseq_mask, :]
            dist = cuda_dist(probe_x, gallery_x, metric)
            eval_results = compute_ACC_mAP(
                dist.cpu().numpy(), probe_y, gallery_y, view[pseq_mask], view[gseq_mask])
            acc[type_][v1] = np.round(eval_results[0] * 100, 2)
            mean_ap[type_][v1] = np.round(eval_results[1] * 100, 2)

    result_dict = {}
    msg_mgr.log_info(
        '===Cross View Gallery Evaluation (Excluded identical-view cases)===')
    out_acc_str = "========= Rank@1 Acc =========\n"
    out_map_str = "============= mAP ============\n"
    for type_ in probe_seq_dict[dataset].keys():
        avg_acc = np.mean(acc[type_])
        avg_map = np.mean(mean_ap[type_])
        result_dict[f'scalar/test_accuracy/{type_}-Rank@1'] = avg_acc
        result_dict[f'scalar/test_accuracy/{type_}-mAP'] = avg_map
        out_acc_str += f"{type_}:\t{acc[type_]}, mean: {avg_acc:.2f}%\n"
        out_map_str += f"{type_}:\t{mean_ap[type_]}, mean: {avg_map:.2f}%\n"
    # msg_mgr.log_info(f'========= Rank@1 Acc =========')
    msg_mgr.log_info(f'{out_acc_str}')
    # msg_mgr.log_info(f'========= mAP =========')
    msg_mgr.log_info(f'{out_map_str}')
    return result_dict

# Modified From https://github.com/AbnerHqC/GaitSet/blob/master/model/utils/evaluator.py

#
# def single_view_gallery_evaluation(feature, label, seq_type, view, dataset, metric):
#     probe_seq_dict = {'CASIA-B': {'NM': ['nm-05', 'nm-06'], 'BG': ['bg-01', 'bg-02'], 'CL': ['cl-01', 'cl-02']},
#                       'OUMVLP': {'NM': ['00']},
#                       'CASIA-E': {'NM': ['H-scene2-nm-1', 'H-scene2-nm-2', 'L-scene2-nm-1', 'L-scene2-nm-2', 'H-scene3-nm-1', 'H-scene3-nm-2', 'L-scene3-nm-1', 'L-scene3-nm-2', 'H-scene3_s-nm-1', 'H-scene3_s-nm-2', 'L-scene3_s-nm-1', 'L-scene3_s-nm-2', ],
#                                   'BG': ['H-scene2-bg-1', 'H-scene2-bg-2', 'L-scene2-bg-1', 'L-scene2-bg-2', 'H-scene3-bg-1', 'H-scene3-bg-2', 'L-scene3-bg-1', 'L-scene3-bg-2', 'H-scene3_s-bg-1', 'H-scene3_s-bg-2', 'L-scene3_s-bg-1', 'L-scene3_s-bg-2'],
#                                   'CL': ['H-scene2-cl-1', 'H-scene2-cl-2', 'L-scene2-cl-1', 'L-scene2-cl-2', 'H-scene3-cl-1', 'H-scene3-cl-2', 'L-scene3-cl-1', 'L-scene3-cl-2', 'H-scene3_s-cl-1', 'H-scene3_s-cl-2', 'L-scene3_s-cl-1', 'L-scene3_s-cl-2']
#                                   },
#                       'SUSTech1K': {'Normal': ['01-nm'], 'Bag': ['bg'], 'Clothing': ['cl'], 'Carrying':['cr'], 'Umberalla': ['ub'], 'Uniform': ['uf'], 'Occlusion': ['oc'],'Night': ['nt'], 'Overall': ['01','02','03','04']}
#                       }
#     gallery_seq_dict = {'CASIA-B': ['nm-01', 'nm-02', 'nm-03', 'nm-04'],
#                         'OUMVLP': ['01'],
#                         'CASIA-E': ['H-scene1-nm-1', 'H-scene1-nm-2', 'L-scene1-nm-1', 'L-scene1-nm-2'],
#                         'SUSTech1K': ['00-nm'],}
#     msg_mgr = get_msg_mgr()
#     acc = {}
#     view_list = sorted(np.unique(view))
#     num_rank = 1
#     if dataset == 'CASIA-E':
#         view_list.remove("270")
#     if dataset == 'SUSTech1K':
#         num_rank = 5
#     view_num = len(view_list)
#
#     for (type_, probe_seq) in probe_seq_dict[dataset].items():
#         acc[type_] = np.zeros((view_num, view_num, num_rank)) - 1.
#         for (v1, probe_view) in enumerate(view_list):
#             pseq_mask = np.isin(seq_type, probe_seq) & np.isin(
#                 view, probe_view)
#             pseq_mask = pseq_mask if 'SUSTech1K' not in dataset   else np.any(np.asarray(
#                         [np.char.find(seq_type, probe)>=0 for probe in probe_seq]), axis=0
#                             ) & np.isin(view, probe_view) # For SUSTech1K only
#             probe_x = feature[pseq_mask, :]
#             probe_y = label[pseq_mask]
#
#             for (v2, gallery_view) in enumerate(view_list):
#                 gseq_mask = np.isin(seq_type, gallery_seq_dict[dataset]) & np.isin(
#                     view, [gallery_view])
#                 gseq_mask = gseq_mask if 'SUSTech1K' not in dataset  else np.any(np.asarray(
#                             [np.char.find(seq_type, gallery)>=0 for gallery in gallery_seq_dict[dataset]]), axis=0
#                                 ) & np.isin(view, [gallery_view]) # For SUSTech1K only
#                 gallery_y = label[gseq_mask]
#                 gallery_x = feature[gseq_mask, :]
#                 dist = cuda_dist(probe_x, gallery_x, metric)
#                 idx = dist.topk(num_rank, largest=False)[1].cpu().numpy()
#                 acc[type_][v1, v2, :] = np.round(np.sum(np.cumsum(np.reshape(probe_y, [-1, 1]) == gallery_y[idx[:, 0:num_rank]], 1) > 0,
#                                                      0) * 100 / dist.shape[0], 2)
#
#     result_dict = {}
#     msg_mgr.log_info('===Rank-1 (Exclude identical-view cases)===')
#     out_str = ""
#     for rank in range(num_rank):
#         out_str = ""
#         for type_ in probe_seq_dict[dataset].keys():
#             sub_acc = de_diag(acc[type_][:,:,rank], each_angle=True)
#             if rank == 0:
#                 msg_mgr.log_info(f'{type_}@R{rank+1}: {sub_acc}')
#                 result_dict[f'scalar/test_accuracy/{type_}@R{rank+1}'] = np.mean(sub_acc)
#             out_str += f"{type_}@R{rank+1}: {np.mean(sub_acc):.2f}%\t"
#         msg_mgr.log_info(out_str)
#     return result_dict

# def single_view_gallery_evaluation(
#         feature,
#         label,
#         seq_type,
#         view,
#         dataset,
#         metric,
#         prediction_save_path="analysis/teed_cl_nt.csv",
#         model_tag="TEED"):
#     """
#     Single-view gallery evaluation.
#
#     For SUSTech1K, prediction_save_path enables per-sample Rank-1
#     prediction export for Clothing and Night. Each exported record
#     corresponds to one probe sequence evaluated against one gallery view.
#
#     Args:
#         feature: Sequence-level features, shape [N, ...].
#         label: Identity labels of N sequences.
#         seq_type: Sequence types of N sequences.
#         view: View labels of N sequences.
#         dataset: Dataset name.
#         metric: Distance metric used by cuda_dist.
#         prediction_save_path: Optional CSV path for saving SUSTech1K
#             CL/NT predictions.
#         model_tag: Name written into the exported CSV, e.g., "TEED"
#             or "MUGE".
#
#     Returns:
#         result_dict: Evaluation results in the original format.
#     """
#     import csv
#     import json
#     from pathlib import Path
#
#     import numpy as np
#
#     probe_seq_dict = {
#         "CASIA-B": {
#             "NM": ["nm-05", "nm-06"],
#             "BG": ["bg-01", "bg-02"],
#             "CL": ["cl-01", "cl-02"],
#         },
#         "OUMVLP": {
#             "NM": ["00"],
#         },
#         "CASIA-E": {
#             "NM": [
#                 "H-scene2-nm-1", "H-scene2-nm-2",
#                 "L-scene2-nm-1", "L-scene2-nm-2",
#                 "H-scene3-nm-1", "H-scene3-nm-2",
#                 "L-scene3-nm-1", "L-scene3-nm-2",
#                 "H-scene3_s-nm-1", "H-scene3_s-nm-2",
#                 "L-scene3_s-nm-1", "L-scene3_s-nm-2",
#             ],
#             "BG": [
#                 "H-scene2-bg-1", "H-scene2-bg-2",
#                 "L-scene2-bg-1", "L-scene2-bg-2",
#                 "H-scene3-bg-1", "H-scene3-bg-2",
#                 "L-scene3-bg-1", "L-scene3-bg-2",
#                 "H-scene3_s-bg-1", "H-scene3_s-bg-2",
#                 "L-scene3_s-bg-1", "L-scene3_s-bg-2",
#             ],
#             "CL": [
#                 "H-scene2-cl-1", "H-scene2-cl-2",
#                 "L-scene2-cl-1", "L-scene2-cl-2",
#                 "H-scene3-cl-1", "H-scene3-cl-2",
#                 "L-scene3-cl-1", "L-scene3-cl-2",
#                 "H-scene3_s-cl-1", "H-scene3_s-cl-2",
#                 "L-scene3_s-cl-1", "L-scene3_s-cl-2",
#             ],
#         },
#         "SUSTech1K": {
#             "Normal": ["01-nm"],
#             "Bag": ["bg"],
#             "Clothing": ["cl"],
#             "Carrying": ["cr"],
#             "Umberalla": ["ub"],
#             "Uniform": ["uf"],
#             "Occlusion": ["oc"],
#             "Night": ["nt"],
#             "Overall": ["01", "02", "03", "04"],
#         },
#     }
#
#     gallery_seq_dict = {
#         "CASIA-B": ["nm-01", "nm-02", "nm-03", "nm-04"],
#         "OUMVLP": ["01"],
#         "CASIA-E": [
#             "H-scene1-nm-1",
#             "H-scene1-nm-2",
#             "L-scene1-nm-1",
#             "L-scene1-nm-2",
#         ],
#         "SUSTech1K": ["00-nm"],
#     }
#
#     def to_text(value):
#         if isinstance(value, bytes):
#             return value.decode("utf-8")
#         if hasattr(value, "item"):
#             value = value.item()
#         return str(value)
#
#     def match_sequence_patterns(sequence_array, patterns):
#         """Substring matching used by the original SUSTech1K protocol."""
#         masks = [
#             np.char.find(sequence_array, str(pattern)) >= 0
#             for pattern in patterns
#         ]
#         return np.any(np.asarray(masks), axis=0)
#
#     def save_prediction_records(records, save_path):
#         save_path = Path(save_path)
#         save_path.parent.mkdir(parents=True, exist_ok=True)
#
#         if not records:
#             raise RuntimeError(
#                 "No SUSTech1K Clothing/Night predictions were generated."
#             )
#
#         fieldnames = [
#             "model_tag",
#             "condition",
#             "probe_uid",
#             "probe_index",
#             "true_id",
#             "seq_type",
#             "probe_view",
#             "gallery_view",
#             "pred_id",
#             "correct",
#             "top1_distance",
#             "top5_pred_ids",
#             "top5_distances",
#         ]
#
#         with save_path.open(
#                 "w",
#                 newline="",
#                 encoding="utf-8") as csv_file:
#             writer = csv.DictWriter(
#                 csv_file,
#                 fieldnames=fieldnames,
#             )
#             writer.writeheader()
#             writer.writerows(records)
#
#     if dataset not in probe_seq_dict:
#         raise KeyError(f"Unsupported dataset: {dataset}")
#
#     label_array = np.asarray(label)
#     seq_type_array = np.asarray(
#         [to_text(value) for value in seq_type]
#     )
#     view_array = np.asarray(
#         [to_text(value) for value in view]
#     )
#
#     if not (
#         len(feature)
#         == len(label_array)
#         == len(seq_type_array)
#         == len(view_array)
#     ):
#         raise ValueError(
#             "feature, label, seq_type, and view must have equal lengths."
#         )
#
#     msg_mgr = get_msg_mgr()
#     acc = {}
#     prediction_records = []
#
#     view_list = sorted(np.unique(view_array).tolist())
#
#     num_rank = 5 if dataset == "SUSTech1K" else 1
#
#     if dataset == "CASIA-E" and "270" in view_list:
#         view_list.remove("270")
#
#     view_num = len(view_list)
#
#     for type_, probe_seq in probe_seq_dict[dataset].items():
#         acc[type_] = (
#             np.zeros((view_num, view_num, num_rank), dtype=np.float64)
#             - 1.0
#         )
#
#         for v1, probe_view in enumerate(view_list):
#             if dataset == "SUSTech1K":
#                 probe_seq_mask = match_sequence_patterns(
#                     seq_type_array,
#                     probe_seq,
#                 )
#             else:
#                 probe_seq_mask = np.isin(
#                     seq_type_array,
#                     probe_seq,
#                 )
#
#             probe_mask = (
#                 probe_seq_mask
#                 & np.isin(view_array, [probe_view])
#             )
#
#             probe_x = feature[probe_mask, :]
#             probe_y = label_array[probe_mask]
#             probe_seq_values = seq_type_array[probe_mask]
#             probe_view_values = view_array[probe_mask]
#             probe_global_indices = np.flatnonzero(probe_mask)
#
#             if len(probe_y) == 0:
#                 raise RuntimeError(
#                     f"No probes found for dataset={dataset}, "
#                     f"type={type_}, view={probe_view}."
#                 )
#
#             probe_uids = [
#                 "{}|{}|{}".format(
#                     to_text(probe_y[index]),
#                     to_text(probe_seq_values[index]),
#                     to_text(probe_view_values[index]),
#                 )
#                 for index in range(len(probe_y))
#             ]
#
#             # label + seq_type + view should uniquely identify a sequence.
#             if len(probe_uids) != len(set(probe_uids)):
#                 raise RuntimeError(
#                     "Duplicated probe UID detected for "
#                     f"type={type_}, view={probe_view}. "
#                     "Include the original sequence path in probe_uid "
#                     "before comparing different runs."
#                 )
#
#             for v2, gallery_view in enumerate(view_list):
#                 if dataset == "SUSTech1K":
#                     gallery_seq_mask = match_sequence_patterns(
#                         seq_type_array,
#                         gallery_seq_dict[dataset],
#                     )
#                 else:
#                     gallery_seq_mask = np.isin(
#                         seq_type_array,
#                         gallery_seq_dict[dataset],
#                     )
#
#                 gallery_mask = (
#                     gallery_seq_mask
#                     & np.isin(view_array, [gallery_view])
#                 )
#
#                 gallery_x = feature[gallery_mask, :]
#                 gallery_y = label_array[gallery_mask]
#
#                 if len(gallery_y) < num_rank:
#                     raise RuntimeError(
#                         f"Gallery size {len(gallery_y)} is smaller than "
#                         f"Rank-{num_rank} for gallery view {gallery_view}."
#                     )
#
#                 dist = cuda_dist(
#                     probe_x,
#                     gallery_x,
#                     metric,
#                 )
#
#                 topk_result = dist.topk(
#                     num_rank,
#                     largest=False,
#                 )
#
#                 topk_indices = (
#                     topk_result.indices
#                     .cpu()
#                     .numpy()
#                 )
#                 topk_distances = (
#                     topk_result.values
#                     .cpu()
#                     .numpy()
#                 )
#
#                 topk_pred_labels = gallery_y[
#                     topk_indices[:, :num_rank]
#                 ]
#
#                 rank_matches = (
#                     np.reshape(probe_y, [-1, 1])
#                     == topk_pred_labels
#                 )
#
#                 cumulative_hits = (
#                     np.cumsum(rank_matches, axis=1) > 0
#                 )
#
#                 acc[type_][v1, v2, :] = np.round(
#                     np.mean(
#                         cumulative_hits,
#                         axis=0,
#                     ) * 100.0,
#                     2,
#                 )
#
#                 # Save only official cross-view CL and NT decisions.
#                 if (
#                     dataset == "SUSTech1K"
#                     and type_ in {"Clothing", "Night"}
#                     and probe_view != gallery_view
#                 ):
#                     condition = {
#                         "Clothing": "CL",
#                         "Night": "NT",
#                     }[type_]
#
#                     for sample_index in range(len(probe_y)):
#                         true_id = to_text(
#                             probe_y[sample_index]
#                         )
#                         pred_id = to_text(
#                             topk_pred_labels[sample_index, 0]
#                         )
#
#                         prediction_records.append({
#                             "model_tag": model_tag or "unknown",
#                             "condition": condition,
#                             "probe_uid": probe_uids[sample_index],
#                             "probe_index": int(
#                                 probe_global_indices[sample_index]
#                             ),
#                             "true_id": true_id,
#                             "seq_type": to_text(
#                                 probe_seq_values[sample_index]
#                             ),
#                             "probe_view": to_text(
#                                 probe_view_values[sample_index]
#                             ),
#                             "gallery_view": to_text(
#                                 gallery_view
#                             ),
#                             "pred_id": pred_id,
#                             "correct": int(pred_id == true_id),
#                             "top1_distance": float(
#                                 topk_distances[sample_index, 0]
#                             ),
#                             "top5_pred_ids": json.dumps(
#                                 [
#                                     to_text(value)
#                                     for value in topk_pred_labels[
#                                         sample_index
#                                     ]
#                                 ],
#                                 ensure_ascii=False,
#                             ),
#                             "top5_distances": json.dumps(
#                                 [
#                                     float(value)
#                                     for value in topk_distances[
#                                         sample_index
#                                     ]
#                                 ]
#                             ),
#                         })
#
#     result_dict = {}
#
#     msg_mgr.log_info(
#         "===Rank-1 (Exclude identical-view cases)==="
#     )
#
#     for rank in range(num_rank):
#         out_str = ""
#
#         for type_ in probe_seq_dict[dataset].keys():
#             sub_acc = de_diag(
#                 acc[type_][:, :, rank],
#                 each_angle=True,
#             )
#
#             if rank == 0:
#                 msg_mgr.log_info(
#                     f"{type_}@R{rank + 1}: {sub_acc}"
#                 )
#
#                 result_dict[
#                     f"scalar/test_accuracy/{type_}@R{rank + 1}"
#                 ] = np.mean(sub_acc)
#
#             out_str += (
#                 f"{type_}@R{rank + 1}: "
#                 f"{np.mean(sub_acc):.2f}%\t"
#             )
#
#         msg_mgr.log_info(out_str)
#
#     if (
#         dataset == "SUSTech1K"
#         and prediction_save_path is not None
#     ):
#         save_prediction_records(
#             prediction_records,
#             prediction_save_path,
#         )
#
#         msg_mgr.log_info(
#             "Saved SUSTech1K CL/NT predictions to "
#             f"{prediction_save_path}"
#         )
#
#     return result_dict
# def single_view_gallery_evaluation(feature, label, seq_type, view, dataset, metric):
#     # CSCZED uses DE in its sequence IDs for the condition reported as DK.
#     drinking_condition = 'DE'
#     clothing_probes = {
#         condition: [f'{condition}-traj_{trajectory}_1' for trajectory in range(1, 5)]
#         for condition in ('LCL', 'MCL', 'HCL')
#     }
#     regular_probes = {'NM': [f'NM-traj_{trajectory}_1' for trajectory in (1, 3, 4)]}
#     regular_probes.update({
#         condition: [f'{condition}-traj_{trajectory}_1' for trajectory in range(1, 5)]
#         for condition in ('BP', 'TBP', 'TP')
#     })
#     regular_probes[drinking_condition] = [f'DE-traj_{trajectory}_1' for trajectory in range(1, 5)]
#     csczed_probes = {
#         **regular_probes,
#         **clothing_probes,
#         'scenario_1': [seq for group in clothing_probes.values() for seq in group],
#         'scenario_2': [seq for group in regular_probes.values() for seq in group],
#     }
#     is_csczed = dataset == 'CSCZED'
#
#     probe_seq_dict = {'CASIA-B': {'NM': ['nm-05', 'nm-06'], 'BG': ['bg-01', 'bg-02'], 'CL': ['cl-01', 'cl-02']},
#                       'OUMVLP': {'NM': ['00']},
#                       'CASIA-E': {'NM': ['H-scene2-nm-1', 'H-scene2-nm-2', 'L-scene2-nm-1', 'L-scene2-nm-2', 'H-scene3-nm-1', 'H-scene3-nm-2', 'L-scene3-nm-1', 'L-scene3-nm-2', 'H-scene3_s-nm-1', 'H-scene3_s-nm-2', 'L-scene3_s-nm-1', 'L-scene3_s-nm-2', ],
#                                   'BG': ['H-scene2-bg-1', 'H-scene2-bg-2', 'L-scene2-bg-1', 'L-scene2-bg-2', 'H-scene3-bg-1', 'H-scene3-bg-2', 'L-scene3-bg-1', 'L-scene3-bg-2', 'H-scene3_s-bg-1', 'H-scene3_s-bg-2', 'L-scene3_s-bg-1', 'L-scene3_s-bg-2'],
#                                   'CL': ['H-scene2-cl-1', 'H-scene2-cl-2', 'L-scene2-cl-1', 'L-scene2-cl-2', 'H-scene3-cl-1', 'H-scene3-cl-2', 'L-scene3-cl-1', 'L-scene3-cl-2', 'H-scene3_s-cl-1', 'H-scene3_s-cl-2', 'L-scene3_s-cl-1', 'L-scene3_s-cl-2']
#                                   },
#                       'SUSTech1K': {'Normal': ['01-nm'], 'Bag': ['bg'], 'Clothing': ['cl'], 'Carrying':['cr'], 'Umberalla': ['ub'], 'Uniform': ['uf'], 'Occlusion': ['oc'],'Night': ['nt'], 'Overall': ['01','02','03','04']},
#                       'CSCZED': csczed_probes}
#     gallery_seq_dict = {'CASIA-B': ['nm-01', 'nm-02', 'nm-03', 'nm-04'],
#                         'OUMVLP': ['01'],
#                         'CASIA-E': ['H-scene1-nm-1', 'H-scene1-nm-2', 'L-scene1-nm-1', 'L-scene1-nm-2'],
#                         'SUSTech1K': ['00-nm'],
#                         'CSCZED': ['NM-traj_2_1']}
#     msg_mgr = get_msg_mgr()
#     acc = {}
#     view_list = sorted(np.unique(view))
#     if is_csczed:
#         if len(view_list) < 2:
#             raise ValueError('CSCZED evaluation needs at least two views.')
#         label = np.asarray(label)
#         gallery_types = set(gallery_seq_dict[dataset])
#         probe_types = set(csczed_probes['scenario_1'] + csczed_probes['scenario_2'])
#         expected_types = gallery_types | probe_types
#         missing_types = sorted(expected_types.difference(seq_type))
#         if missing_types:
#             raise ValueError(f'CSCZED sequence types are missing: {missing_types}')
#         gallery_ids = set(label[np.isin(seq_type, list(gallery_types))])
#         probe_ids = set(label[np.isin(seq_type, list(probe_types))])
#         missing_ids = sorted(probe_ids - gallery_ids)
#         if missing_ids:
#             raise ValueError(f'CSCZED probe identities have no gallery sequence: {missing_ids}')
#
#     num_rank = 1
#     if dataset == 'CASIA-E':
#         view_list.remove("270")
#     if dataset == 'SUSTech1K':
#         num_rank = 5
#     view_num = len(view_list)
#     for (type_, probe_seq) in probe_seq_dict[dataset].items():
#         acc[type_] = np.zeros((view_num, view_num, num_rank)) - 1.
#         for (v1, probe_view) in enumerate(view_list):
#             pseq_mask = np.isin(seq_type, probe_seq) & np.isin(
#                 view, probe_view)
#
#             pseq_mask = pseq_mask if 'SUSTech1K' not in dataset   else np.any(np.asarray(
#                         [np.char.find(seq_type, probe)>=0 for probe in probe_seq]), axis=0
#                             ) & np.isin(view, probe_view) # For SUSTech1K only
#             probe_x = feature[pseq_mask, :]
#             probe_y = label[pseq_mask]
#             for (v2, gallery_view) in enumerate(view_list):
#                 if is_csczed and probe_view == gallery_view:
#                     continue
#                 gseq_mask = np.isin(seq_type, gallery_seq_dict[dataset]) & np.isin(
#                     view, [gallery_view])
#                 gseq_mask = gseq_mask if 'SUSTech1K' not in dataset  else np.any(np.asarray(
#                             [np.char.find(seq_type, gallery)>=0 for gallery in gallery_seq_dict[dataset]]), axis=0
#                                 ) & np.isin(view, [gallery_view]) # For SUSTech1K only
#                 gallery_y = label[gseq_mask]
#                 gallery_x = feature[gseq_mask, :]
#                 if is_csczed and (len(probe_y) == 0 or len(gallery_y) == 0):
#                     raise ValueError(
#                         f'Empty CSCZED probe/gallery pair for {type_}: '
#                         f'{probe_view} -> {gallery_view}'
#                     )
#                 dist = cuda_dist(probe_x, gallery_x, metric)
#                 idx = dist.topk(num_rank, largest=False)[1].cpu().numpy()
#                 correct = np.reshape(probe_y, [-1, 1]) == gallery_y[idx[:, :num_rank]]
#                 scores = np.sum(np.cumsum(correct, axis=1) > 0, axis=0) * 100 / dist.shape[0]
#                 acc[type_][v1, v2, :] = scores if is_csczed else np.round(scores, 2)
#
#     result_dict = {}
#     msg_mgr.log_info('===Rank-1 (Exclude identical-view cases)===')
#     for rank in range(num_rank):
#         out_str = ""
#         for type_ in probe_seq_dict[dataset].keys():
#             sub_acc = de_diag(acc[type_][:,:,rank], each_angle=True)
#             if rank == 0:
#                 msg_mgr.log_info(f'{type_}@R{rank+1}: {sub_acc}')
#                 result_dict[f'scalar/test_accuracy/{type_}@R{rank+1}'] = np.mean(sub_acc)
#             out_str += f"{type_}@R{rank+1}: {np.mean(sub_acc):.2f}%\t"
#         msg_mgr.log_info(out_str)
#     if is_csczed:
#         head = np.mean([result_dict[f'scalar/test_accuracy/{name}@R1']
#                         for name in (*regular_probes, 'LCL')])
#         tail = np.mean([result_dict[f'scalar/test_accuracy/{name}@R1']
#                         for name in ('MCL', 'HCL')])
#         hthm = 2 * head * tail / (head + tail) if head + tail > 0 else 0.0
#         for name, score in (('Head', head), ('Tail', tail), ('HTHM', hthm)):
#             result_dict[f'scalar/test_accuracy/{name}@R1'] = score
#             msg_mgr.log_info(f'{name}@R1: {score:.2f}%')
#
#     return result_dict

def single_view_gallery_evaluation(feature, label, seq_type, view, dataset, metric,
                                   error_export_dir=None):
    # CSCZED uses DE in its sequence IDs for the condition reported as DK.
    drinking_condition = 'DE'
    clothing_probes = {
        condition: [f'{condition}-traj_{trajectory}_1' for trajectory in range(1, 5)]
        for condition in ('LCL', 'MCL', 'HCL')
    }
    regular_probes = {'NM': [f'NM-traj_{trajectory}_1' for trajectory in (1, 3, 4)]}
    regular_probes.update({
        condition: [f'{condition}-traj_{trajectory}_1' for trajectory in range(1, 5)]
        for condition in ('BP', 'TBP', 'TP')
    })
    regular_probes[drinking_condition] = [f'DE-traj_{trajectory}_1' for trajectory in range(1, 5)]
    csczed_probes = {
        **regular_probes,
        **clothing_probes,
        'scenario_1': [seq for group in clothing_probes.values() for seq in group],
        'scenario_2': [seq for group in regular_probes.values() for seq in group],
    }
    is_csczed = dataset == 'CSCZED'

    probe_seq_dict = {'CASIA-B': {'NM': ['nm-05', 'nm-06'], 'BG': ['bg-01', 'bg-02'], 'CL': ['cl-01', 'cl-02']},
                      'OUMVLP': {'NM': ['00']},
                      'CASIA-E': {'NM': ['H-scene2-nm-1', 'H-scene2-nm-2', 'L-scene2-nm-1', 'L-scene2-nm-2', 'H-scene3-nm-1', 'H-scene3-nm-2', 'L-scene3-nm-1', 'L-scene3-nm-2', 'H-scene3_s-nm-1', 'H-scene3_s-nm-2', 'L-scene3_s-nm-1', 'L-scene3_s-nm-2', ],
                                  'BG': ['H-scene2-bg-1', 'H-scene2-bg-2', 'L-scene2-bg-1', 'L-scene2-bg-2', 'H-scene3-bg-1', 'H-scene3-bg-2', 'L-scene3-bg-1', 'L-scene3-bg-2', 'H-scene3_s-bg-1', 'H-scene3_s-bg-2', 'L-scene3_s-bg-1', 'L-scene3_s-bg-2'],
                                  'CL': ['H-scene2-cl-1', 'H-scene2-cl-2', 'L-scene2-cl-1', 'L-scene2-cl-2', 'H-scene3-cl-1', 'H-scene3-cl-2', 'L-scene3-cl-1', 'L-scene3-cl-2', 'H-scene3_s-cl-1', 'H-scene3_s-cl-2', 'L-scene3_s-cl-1', 'L-scene3_s-cl-2']
                                  },
                      'SUSTech1K': {'Normal': ['01-nm'], 'Bag': ['bg'], 'Clothing': ['cl'], 'Carrying':['cr'], 'Umberalla': ['ub'], 'Uniform': ['uf'], 'Occlusion': ['oc'],'Night': ['nt'], 'Overall': ['01','02','03','04']},
                      'CSCZED': csczed_probes}
    gallery_seq_dict = {'CASIA-B': ['nm-01', 'nm-02', 'nm-03', 'nm-04'],
                        'OUMVLP': ['01'],
                        'CASIA-E': ['H-scene1-nm-1', 'H-scene1-nm-2', 'L-scene1-nm-1', 'L-scene1-nm-2'],
                        'SUSTech1K': ['00-nm'],
                        'CSCZED': ['NM-traj_2_1']}
    msg_mgr = get_msg_mgr()
    acc = {}
    view_list = sorted(np.unique(view))
    if is_csczed:
        if len(view_list) < 2:
            raise ValueError('CSCZED evaluation needs at least two views.')
        label = np.asarray(label)
        gallery_types = set(gallery_seq_dict[dataset])
        probe_types = set(csczed_probes['scenario_1'] + csczed_probes['scenario_2'])
        expected_types = gallery_types | probe_types
        missing_types = sorted(expected_types.difference(seq_type))
        if missing_types:
            raise ValueError(f'CSCZED sequence types are missing: {missing_types}')
        gallery_ids = set(label[np.isin(seq_type, list(gallery_types))])
        probe_ids = set(label[np.isin(seq_type, list(probe_types))])
        missing_ids = sorted(probe_ids - gallery_ids)
        if missing_ids:
            raise ValueError(f'CSCZED probe identities have no gallery sequence: {missing_ids}')

    error_export = None
    if is_csczed and error_export_dir:
        error_export = CSCZEDErrorExport(error_export_dir, label, seq_type, view, metric)

    num_rank = 1
    if dataset == 'CASIA-E':
        view_list.remove("270")
    if dataset == 'SUSTech1K':
        num_rank = 5
    view_num = len(view_list)
    for (type_, probe_seq) in probe_seq_dict[dataset].items():
        acc[type_] = np.zeros((view_num, view_num, num_rank)) - 1.
        for (v1, probe_view) in enumerate(view_list):
            pseq_mask = np.isin(seq_type, probe_seq) & np.isin(
                view, probe_view)

            pseq_mask = pseq_mask if 'SUSTech1K' not in dataset   else np.any(np.asarray(
                        [np.char.find(seq_type, probe)>=0 for probe in probe_seq]), axis=0
                            ) & np.isin(view, probe_view) # For SUSTech1K only
            probe_x = feature[pseq_mask, :]
            probe_y = label[pseq_mask]
            for (v2, gallery_view) in enumerate(view_list):
                if is_csczed and probe_view == gallery_view:
                    continue
                gseq_mask = np.isin(seq_type, gallery_seq_dict[dataset]) & np.isin(
                    view, [gallery_view])
                gseq_mask = gseq_mask if 'SUSTech1K' not in dataset  else np.any(np.asarray(
                            [np.char.find(seq_type, gallery)>=0 for gallery in gallery_seq_dict[dataset]]), axis=0
                                ) & np.isin(view, [gallery_view]) # For SUSTech1K only
                gallery_y = label[gseq_mask]
                gallery_x = feature[gseq_mask, :]
                if is_csczed and (len(probe_y) == 0 or len(gallery_y) == 0):
                    raise ValueError(
                        f'Empty CSCZED probe/gallery pair for {type_}: '
                        f'{probe_view} -> {gallery_view}'
                    )
                dist = cuda_dist(probe_x, gallery_x, metric)
                idx = dist.topk(num_rank, largest=False)[1].cpu().numpy()
                correct = np.reshape(probe_y, [-1, 1]) == gallery_y[idx[:, :num_rank]]
                scores = np.sum(np.cumsum(correct, axis=1) > 0, axis=0) * 100 / dist.shape[0]
                acc[type_][v1, v2, :] = scores if is_csczed else np.round(scores, 2)
                # Scenario groups repeat condition probes already counted here.
                if error_export is not None and type_ not in ('scenario_1', 'scenario_2'):
                    scenario = 'scenario_1' if type_ in clothing_probes else 'scenario_2'
                    error_export.collect(type_, scenario, np.flatnonzero(pseq_mask),
                                         np.flatnonzero(gseq_mask), idx[:, 0], correct[:, 0], dist)

    result_dict = {}
    msg_mgr.log_info('===Rank-1 (Exclude identical-view cases)===')
    for rank in range(num_rank):
        out_str = ""
        for type_ in probe_seq_dict[dataset].keys():
            sub_acc = de_diag(acc[type_][:,:,rank], each_angle=True)
            if rank == 0:
                msg_mgr.log_info(f'{type_}@R{rank+1}: {sub_acc}')
                result_dict[f'scalar/test_accuracy/{type_}@R{rank+1}'] = np.mean(sub_acc)
            out_str += f"{type_}@R{rank+1}: {np.mean(sub_acc):.2f}%\t"
        msg_mgr.log_info(out_str)
    if is_csczed:
        head = np.mean([result_dict[f'scalar/test_accuracy/{name}@R1']
                        for name in (*regular_probes, 'LCL')])
        tail = np.mean([result_dict[f'scalar/test_accuracy/{name}@R1']
                        for name in ('MCL', 'HCL')])
        hthm = 2 * head * tail / (head + tail) if head + tail > 0 else 0.0
        for name, score in (('Head', head), ('Tail', tail), ('HTHM', hthm)):
            result_dict[f'scalar/test_accuracy/{name}@R1'] = score
            msg_mgr.log_info(f'{name}@R1: {score:.2f}%')

    if error_export is not None:
        export_path = error_export.write()
        msg_mgr.log_info(f'CSCZED Rank-1 errors exported to {export_path.resolve()}')

    return result_dict




# def evaluate_indoor_dataset(data, dataset, metric='euc', cross_view_gallery=False):
#     feature, label, seq_type, view = data['embeddings'], data['labels'], data['types'], data['views']
#     label = np.array(label)
#     view = np.array(view)
#
#     if dataset not in ('CASIA-B', 'OUMVLP', 'CASIA-E', 'SUSTech1K','CSCZED'):
#         raise KeyError("DataSet %s hasn't been supported !" % dataset)
#     if cross_view_gallery:
#         return cross_view_gallery_evaluation(
#             feature, label, seq_type, view, dataset, metric)
#     else:
#         return single_view_gallery_evaluation(
#             feature, label, seq_type, view, dataset, metric)
def evaluate_indoor_dataset(
    data, dataset, metric='euc', cross_view_gallery=False,
    error_export_dir=None
):
    feature = data['embeddings']
    label = np.asarray(data['labels'])
    seq_type = data['types']
    view = np.asarray(data['views'])

    if dataset not in ('CASIA-B', 'OUMVLP', 'CASIA-E', 'SUSTech1K', 'CSCZED'):
        raise KeyError(f"DataSet {dataset} hasn't been supported!")

    if cross_view_gallery:
        if dataset == 'CSCZED':
            raise ValueError('CSCZED uses a separate gallery for each gallery view.')
        return cross_view_gallery_evaluation(
            feature, label, seq_type, view, dataset, metric
        )

    return single_view_gallery_evaluation(
        feature, label, seq_type, view, dataset, metric,
        error_export_dir=error_export_dir
    )

def evaluate_real_scene(data, dataset, metric='euc'):
    msg_mgr = get_msg_mgr()
    feature, label, seq_type = data['embeddings'], data['labels'], data['types']
    label = np.array(label)

    gallery_seq_type = {'0001-1000': ['1', '2'],
                        "HID2021": ['0'], '0001-1000-test': ['0'],
                        'GREW': ['01'], 'TTG-200': ['1']}
    probe_seq_type = {'0001-1000': ['3', '4', '5', '6'],
                      "HID2021": ['1'], '0001-1000-test': ['1'],
                      'GREW': ['02'], 'TTG-200': ['2', '3', '4', '5', '6']}

    num_rank = 20
    acc = np.zeros([num_rank]) - 1.
    gseq_mask = np.isin(seq_type, gallery_seq_type[dataset])
    gallery_x = feature[gseq_mask, :]
    gallery_y = label[gseq_mask]
    pseq_mask = np.isin(seq_type, probe_seq_type[dataset])
    probe_x = feature[pseq_mask, :]
    probe_y = label[pseq_mask]

    dist = cuda_dist(probe_x, gallery_x, metric)
    idx = dist.topk(num_rank, largest=False)[1].cpu().numpy()
    acc = np.round(np.sum(np.cumsum(np.reshape(probe_y, [-1, 1]) == gallery_y[idx[:, 0:num_rank]], 1) > 0,
                          0) * 100 / dist.shape[0], 2)
    msg_mgr.log_info('==Rank-1==')
    msg_mgr.log_info('%.3f' % (np.mean(acc[0])))
    msg_mgr.log_info('==Rank-5==')
    msg_mgr.log_info('%.3f' % (np.mean(acc[4])))
    msg_mgr.log_info('==Rank-10==')
    msg_mgr.log_info('%.3f' % (np.mean(acc[9])))
    msg_mgr.log_info('==Rank-20==')
    msg_mgr.log_info('%.3f' % (np.mean(acc[19])))
    return {"scalar/test_accuracy/Rank-1": np.mean(acc[0]), "scalar/test_accuracy/Rank-5": np.mean(acc[4])}


def GREW_submission(data, dataset, metric='euc'):
    get_msg_mgr().log_info("Evaluating GREW")
    feature, label, seq_type, view = data['embeddings'], data['labels'], data['types'], data['views']
    label = np.array(label)
    view = np.array(view)
    gallery_seq_type = {'GREW': ['01', '02']}
    probe_seq_type = {'GREW': ['03']}
    gseq_mask = np.isin(seq_type, gallery_seq_type[dataset])
    gallery_x = feature[gseq_mask, :]
    gallery_y = label[gseq_mask]
    pseq_mask = np.isin(seq_type, probe_seq_type[dataset])
    probe_x = feature[pseq_mask, :]
    probe_y = view[pseq_mask]

    num_rank = 20
    dist = cuda_dist(probe_x, gallery_x, metric)
    idx = dist.topk(num_rank, largest=False)[1].cpu().numpy()

    save_path = os.path.join(
        "GREW_result/"+strftime('%Y-%m%d-%H%M%S', localtime())+".csv")
    mkdir("GREW_result")
    with open(save_path, "w") as f:
        f.write("videoId,rank1,rank2,rank3,rank4,rank5,rank6,rank7,rank8,rank9,rank10,rank11,rank12,rank13,rank14,rank15,rank16,rank17,rank18,rank19,rank20\n")
        for i in range(len(idx)):
            r_format = [int(idx) for idx in gallery_y[idx[i, 0:num_rank]]]
            output_row = '{}'+',{}'*num_rank+'\n'
            f.write(output_row.format(probe_y[i], *r_format))
        print("GREW result saved to {}/{}".format(os.getcwd(), save_path))
    return


def HID_submission(data, dataset, rerank=True, metric='euc'):
    msg_mgr = get_msg_mgr()
    msg_mgr.log_info("Evaluating HID")
    feature, label, seq_type = data['embeddings'], data['labels'], data['views']
    label = np.array(label)
    seq_type = np.array(seq_type)
    probe_mask = (label == "probe")
    gallery_mask = (label != "probe")
    gallery_x = feature[gallery_mask, :]
    gallery_y = label[gallery_mask]
    probe_x = feature[probe_mask, :]
    probe_y = seq_type[probe_mask]
    if rerank:
        feat = np.concatenate([probe_x, gallery_x])
        dist = cuda_dist(feat, feat, metric).cpu().numpy()
        msg_mgr.log_info("Starting Re-ranking")
        re_rank = re_ranking(
            dist, probe_x.shape[0], k1=6, k2=6, lambda_value=0.3)
        idx = np.argsort(re_rank, axis=1)
    else:
        dist = cuda_dist(probe_x, gallery_x, metric)
        idx = dist.cpu().sort(1)[1].numpy()

    save_path = os.path.join(
        "HID_result/"+strftime('%Y-%m%d-%H%M%S', localtime())+".csv")
    mkdir("HID_result")
    with open(save_path, "w") as f:
        f.write("videoID,label\n")
        for i in range(len(idx)):
            f.write("{},{}\n".format(probe_y[i], gallery_y[idx[i, 0]]))
        print("HID result saved to {}/{}".format(os.getcwd(), save_path))
    return


def evaluate_segmentation(data, dataset):
    labels = data['mask']
    pred = data['pred']
    miou = mean_iou(pred, labels)
    get_msg_mgr().log_info('mIOU: %.3f' % (miou.mean()))
    return {"scalar/test_accuracy/mIOU": miou}


def evaluate_Gait3D(data, dataset, metric='euc'):
    msg_mgr = get_msg_mgr()

    features, labels, cams, time_seqs = data['embeddings'], data['labels'], data['types'], data['views']
    import json
    probe_sets = json.load(
        open('./datasets/Gait3D/Gait3D.json', 'rb'))['PROBE_SET']
    probe_mask = []
    for id, ty, sq in zip(labels, cams, time_seqs):
        if '-'.join([id, ty, sq]) in probe_sets:
            probe_mask.append(True)
        else:
            probe_mask.append(False)
    probe_mask = np.array(probe_mask)

    # probe_features = features[:probe_num]
    probe_features = features[probe_mask]
    # gallery_features = features[probe_num:]
    gallery_features = features[~probe_mask]
    # probe_lbls = np.asarray(labels[:probe_num])
    # gallery_lbls = np.asarray(labels[probe_num:])
    probe_lbls = np.asarray(labels)[probe_mask]
    gallery_lbls = np.asarray(labels)[~probe_mask]

    results = {}
    msg_mgr.log_info(f"The test metric you choose is {metric}.")
    dist = cuda_dist(probe_features, gallery_features, metric).cpu().numpy()
    cmc, all_AP, all_INP = evaluate_rank(dist, probe_lbls, gallery_lbls)

    mAP = np.mean(all_AP)
    mINP = np.mean(all_INP)
    for r in [1, 5, 10]:
        results['scalar/test_accuracy/Rank-{}'.format(r)] = cmc[r - 1] * 100
    results['scalar/test_accuracy/mAP'] = mAP * 100
    results['scalar/test_accuracy/mINP'] = mINP * 100

    # print_csv_format(dataset_name, results)
    msg_mgr.log_info(results)
    return results


def evaluate_CCPG(data, dataset, metric='euc'):
    msg_mgr = get_msg_mgr()

    feature, label, seq_type, view = data['embeddings'], data['labels'], data['types'], data['views']

    label = np.array(label)
    for i in range(len(view)):
        view[i] = view[i].split("_")[0]
    view_np = np.array(view)
    view_list = list(set(view))
    view_list.sort()

    view_num = len(view_list)

    probe_seq_dict = {'CCPG': [["U0_D0_BG", "U0_D0"], [
        "U3_D3"], ["U1_D0"], ["U0_D0_BG"]]}

    gallery_seq_dict = {
        'CCPG': [["U1_D1", "U2_D2", "U3_D3"], ["U0_D3"], ["U1_D1"], ["U0_D0"]]}
    if dataset not in (probe_seq_dict or gallery_seq_dict):
        raise KeyError("DataSet %s hasn't been supported !" % dataset)
    num_rank = 5
    acc = np.zeros([len(probe_seq_dict[dataset]),
                   view_num, view_num, num_rank]) - 1.

    ap_save = []
    cmc_save = []
    minp = []
    for (p, probe_seq) in enumerate(probe_seq_dict[dataset]):
        # for gallery_seq in gallery_seq_dict[dataset]:
        gallery_seq = gallery_seq_dict[dataset][p]
        gseq_mask = np.isin(seq_type, gallery_seq)
        gallery_x = feature[gseq_mask, :]
        # print("gallery_x", gallery_x.shape)
        gallery_y = label[gseq_mask]
        gallery_view = view_np[gseq_mask]

        pseq_mask = np.isin(seq_type, probe_seq)
        probe_x = feature[pseq_mask, :]
        probe_y = label[pseq_mask]
        probe_view = view_np[pseq_mask]

        msg_mgr.log_info(
            ("gallery length", len(gallery_y), gallery_seq, "probe length", len(probe_y), probe_seq))
        distmat = cuda_dist(probe_x, gallery_x, metric).cpu().numpy()
        # cmc, ap = evaluate(distmat, probe_y, gallery_y, probe_view, gallery_view)
        cmc, ap, inp = evaluate_many(
            distmat, probe_y, gallery_y, probe_view, gallery_view)
        ap_save.append(ap)
        cmc_save.append(cmc[0])
        minp.append(inp)

    # print(ap_save, cmc_save)

    msg_mgr.log_info(
        '===Rank-1 (Exclude identical-view cases for Person Re-Identification)===')
    msg_mgr.log_info('CL: %.3f,\tUP: %.3f,\tDN: %.3f,\tBG: %.3f' % (
        cmc_save[0]*100, cmc_save[1]*100, cmc_save[2]*100, cmc_save[3]*100))

    msg_mgr.log_info(
        '===mAP (Exclude identical-view cases for Person Re-Identification)===')
    msg_mgr.log_info('CL: %.3f,\tUP: %.3f,\tDN: %.3f,\tBG: %.3f' % (
        ap_save[0]*100, ap_save[1]*100, ap_save[2]*100, ap_save[3]*100))

    msg_mgr.log_info(
        '===mINP (Exclude identical-view cases for Person Re-Identification)===')
    msg_mgr.log_info('CL: %.3f,\tUP: %.3f,\tDN: %.3f,\tBG: %.3f' %
                     (minp[0]*100, minp[1]*100, minp[2]*100, minp[3]*100))

    for (p, probe_seq) in enumerate(probe_seq_dict[dataset]):
        # for gallery_seq in gallery_seq_dict[dataset]:
        gallery_seq = gallery_seq_dict[dataset][p]
        for (v1, probe_view) in enumerate(view_list):
            for (v2, gallery_view) in enumerate(view_list):
                gseq_mask = np.isin(seq_type, gallery_seq) & np.isin(
                    view, [gallery_view])
                gallery_x = feature[gseq_mask, :]
                gallery_y = label[gseq_mask]

                pseq_mask = np.isin(seq_type, probe_seq) & np.isin(
                    view, [probe_view])
                probe_x = feature[pseq_mask, :]
                probe_y = label[pseq_mask]

                dist = cuda_dist(probe_x, gallery_x, metric)
                idx = dist.sort(1)[1].cpu().numpy()
                # print(p, v1, v2, "\n")
                acc[p, v1, v2, :] = np.round(
                    np.sum(np.cumsum(np.reshape(probe_y, [-1, 1]) == gallery_y[idx[:, 0:num_rank]], 1) > 0,
                           0) * 100 / dist.shape[0], 2)
    result_dict = {}
    for i in range(1):
        msg_mgr.log_info(
            '===Rank-%d (Include identical-view cases)===' % (i + 1))
        msg_mgr.log_info('CL: %.3f,\tUP: %.3f,\tDN: %.3f,\tBG: %.3f' % (
            np.mean(acc[0, :, :, i]),
            np.mean(acc[1, :, :, i]),
            np.mean(acc[2, :, :, i]),
            np.mean(acc[3, :, :, i])))
    for i in range(1):
        msg_mgr.log_info(
            '===Rank-%d (Exclude identical-view cases)===' % (i + 1))
        msg_mgr.log_info('CL: %.3f,\tUP: %.3f,\tDN: %.3f,\tBG: %.3f' % (
            de_diag(acc[0, :, :, i]),
            de_diag(acc[1, :, :, i]),
            de_diag(acc[2, :, :, i]),
            de_diag(acc[3, :, :, i])))
    result_dict["scalar/test_accuracy/CL"] = acc[0, :, :, i]
    result_dict["scalar/test_accuracy/UP"] = acc[1, :, :, i]
    result_dict["scalar/test_accuracy/DN"] = acc[2, :, :, i]
    result_dict["scalar/test_accuracy/BG"] = acc[3, :, :, i]
    np.set_printoptions(precision=2, floatmode='fixed')
    for i in range(1):
        msg_mgr.log_info(
            '===Rank-%d of each angle (Exclude identical-view cases)===' % (i + 1))
        msg_mgr.log_info('CL: {}'.format(de_diag(acc[0, :, :, i], True)))
        msg_mgr.log_info('UP: {}'.format(de_diag(acc[1, :, :, i], True)))
        msg_mgr.log_info('DN: {}'.format(de_diag(acc[2, :, :, i], True)))
        msg_mgr.log_info('BG: {}'.format(de_diag(acc[3, :, :, i], True)))
    return result_dict

def evaluate_scoliosis(data, dataset, metric='euc'):

    msg_mgr = get_msg_mgr()

    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

    logits = np.array(data['embeddings'])
    labels = data['types']

    # Label mapping: negative->0, neutral->1, positive->2
    label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
    true_ids = np.array([label_map[status] for status in labels])

    pred_ids = np.argmax(logits.mean(-1), axis=-1)

    # Calculate evaluation metrics
    # Total Accuracy: proportion of correctly predicted samples among all samples
    accuracy = accuracy_score(true_ids, pred_ids)

    # Macro-average Precision: average of precision scores for each class
    precision = precision_score(true_ids, pred_ids, average='macro', zero_division=0)

    # Macro-average Recall: average of recall scores for each class
    recall = recall_score(true_ids, pred_ids, average='macro', zero_division=0)

    # Macro-average F1: average of F1 scores for each class
    f1 = f1_score(true_ids, pred_ids, average='macro', zero_division=0)

    # Confusion matrix (for debugging)
    # cm = confusion_matrix(true_ids, pred_ids, labels=[0, 1, 2])
    # class_names = ['Negative', 'Neutral', 'Positive']

    # Print results
    msg_mgr.log_info(f"Total Accuracy: {accuracy*100:.2f}%")
    msg_mgr.log_info(f"Macro-avg Precision: {precision*100:.2f}%")
    msg_mgr.log_info(f"Macro-avg Recall: {recall*100:.2f}%")
    msg_mgr.log_info(f"Macro-avg F1 Score: {f1*100:.2f}%")

    return {
        "scalar/test_accuracy/": accuracy,
        "scalar/test_precision/": precision,
        "scalar/test_recall/": recall,
        "scalar/test_f1/": f1
    }

def evaluate_FreeGait(data, dataset, metric='euc'):
    msg_mgr = get_msg_mgr()

    features, labels, cams, time_seqs = data['embeddings'], data['labels'], data['types'], data['views']
    import json
    probe_sets = json.load(
        open('./datasets/FreeGait/FreeGait.json', 'rb'))['PROBE_SET']

    probe_mask = []
    for id, ty, sq in zip(labels, cams, time_seqs):
        if '-'.join([id, ty, sq]) in probe_sets:
            probe_mask.append(True)
        else:
            probe_mask.append(False)
    probe_mask = np.array(probe_mask)

    # probe_features = features[:probe_num]
    probe_features = features[probe_mask]
    # gallery_features = features[probe_num:]
    gallery_features = features[~probe_mask]
    # probe_lbls = np.asarray(labels[:probe_num])
    # gallery_lbls = np.asarray(labels[probe_num:])
    probe_lbls = np.asarray(labels)[probe_mask]
    gallery_lbls = np.asarray(labels)[~probe_mask]

    results = {}
    msg_mgr.log_info(f"The test metric you choose is {metric}.")
    dist = cuda_dist(probe_features, gallery_features, metric).cpu().numpy()
    cmc, all_AP, all_INP = evaluate_rank(dist, probe_lbls, gallery_lbls)

    mAP = np.mean(all_AP)
    mINP = np.mean(all_INP)
    for r in [1, 5, 10]:
        results['scalar/test_accuracy/Rank-{}'.format(r)] = cmc[r - 1] * 100
    results['scalar/test_accuracy/mAP'] = mAP * 100
    results['scalar/test_accuracy/mINP'] = mINP * 100

    # print_csv_format(dataset_name, results)
    msg_mgr.log_info(results)
    return results

def evaluate_CCGR_MINI(data, dataset, metric='euc'):
    # Copied from https://github.com/ShinanZou/CCGR/blob/CCGR-Benchmark/opengait/evaluation/evaluator.py
    msg_mgr = get_msg_mgr()

    features, labels, cams, time_seqs = data['embeddings'], data['labels'], data['types'], data['views']

    import json
    gallery_sets = json.load(
        open('./datasets/CCGR-MINI/CCGR-MINI.json', 'rb'))['GALLERY_SET']
    probe_mask = []
    for id, ty, sq in zip(labels, cams, time_seqs):
        if '-'.join([id, ty, sq]) in gallery_sets:
            probe_mask.append(False)
        else:
            probe_mask.append(True)
    probe_mask = np.array(probe_mask)
    probe_features = features[probe_mask]
    gallery_features = features[~probe_mask]
    probe_lbls = np.asarray(labels)[probe_mask]
    gallery_lbls = np.asarray(labels)[~probe_mask]

    results = {}
    msg_mgr.log_info(f"The test metric you choose is {metric}.")
    dist = cuda_dist(probe_features, gallery_features, metric).cpu().numpy()
    cmc, all_AP, all_INP = evaluate_rank(dist, probe_lbls, gallery_lbls)

    mAP = np.mean(all_AP)
    mINP = np.mean(all_INP)
    for r in [1, 5, 10]:
        results['scalar/test_accuracy/Rank-{}'.format(r)] = cmc[r - 1] * 100
    results['scalar/test_accuracy/mAP'] = mAP * 100
    results['scalar/test_accuracy/mINP'] = mINP * 100

    msg_mgr.log_info(results)
    return results
