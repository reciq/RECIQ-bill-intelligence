"""
Phase 7 — Step 4: Evaluation + GNNExplainer
============================================
Loads best model, computes per-class P/R/F1 for Table T4,
runs GNNExplainer on one example per anomaly type for Fig 6.
"""

import os, json, torch
import numpy as np
from torch_geometric.nn import SAGEConv, global_mean_pool, global_max_pool
from torch.nn import Linear, BatchNorm1d, Dropout
import torch.nn.functional as F
from torch_geometric.data import DataLoader
from torch_geometric.explain import Explainer, GNNExplainer
from sklearn.metrics import classification_report, precision_recall_fscore_support

BASE     = "/data/RECIQ_Bill_Intelligence"
DATA_DIR = os.path.join(BASE, "phase7/anomaly_dataset")
CKPT_DIR = os.path.join(BASE, "phase7/checkpoints")
RES_DIR  = os.path.join(BASE, "phase7/results")
os.makedirs(RES_DIR, exist_ok=True)

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FEATURE_DIM = 16
HIDDEN_DIM  = 64
NUM_CLASSES = 6

ANOMALY_NAMES = [
    "normal", "price_qty_mismatch", "duplicate_line_item",
    "discount_overflow", "tax_miscalculation", "phantom_sku"
]


class GraphSAGE_Classifier(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.bn1   = BatchNorm1d(hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.bn2   = BatchNorm1d(hidden_dim)
        mlp_in = hidden_dim * 2 + 5
        self.fc1 = Linear(mlp_in, hidden_dim)
        self.fc2 = Linear(hidden_dim, 32)
        self.fc3 = Linear(32, num_classes)
        self.drop = Dropout(0.3)

    def forward(self, x, edge_index, batch, graph_feat=None):
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = self.drop(x)
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x_mean = global_mean_pool(x, batch)
        x_max  = global_max_pool(x, batch)
        x_pool = torch.cat([x_mean, x_max], dim=1)
        if graph_feat is not None:
            if graph_feat.dim() == 1:
                graph_feat = graph_feat.unsqueeze(0)
            x_pool = torch.cat([x_pool, graph_feat], dim=1)
        x_pool = F.relu(self.fc1(x_pool))
        x_pool = self.drop(x_pool)
        x_pool = F.relu(self.fc2(x_pool))
        x_pool = self.drop(x_pool)
        return self.fc3(x_pool)


def main():
    print("=" * 60)
    print("Phase 7 — Step 4: Evaluation + GNNExplainer")
    print("=" * 60)

    # Load test data
    test_graphs = torch.load(os.path.join(DATA_DIR, "test_graphs.pt"), weights_only=False)
    test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)

    # Load model
    model = GraphSAGE_Classifier(FEATURE_DIM, HIDDEN_DIM, NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "best_model.pt"),
                                     map_location=DEVICE))
    model.eval()
    print(f"Model loaded from {CKPT_DIR}/best_model.pt")

    # Full evaluation
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(DEVICE)
            gf = None
            if hasattr(batch, 'graph_feat') and batch.graph_feat is not None:
                try: gf = batch.graph_feat.view(-1, 5)
                except: pass
            out = model(batch.x, batch.edge_index, batch.batch, gf)
            all_preds.extend(out.argmax(dim=1).cpu().numpy())
            all_labels.extend(batch.y.squeeze().cpu().numpy())

    # Per-class metrics for Table T4
    report = classification_report(all_labels, all_preds,
                                   target_names=ANOMALY_NAMES,
                                   output_dict=True)
    report_str = classification_report(all_labels, all_preds,
                                       target_names=ANOMALY_NAMES)
    print("\nPer-class results (Table T4):")
    print(report_str)

    # Format Table T4
    print("\n" + "="*60)
    print("TABLE T4 VALUES")
    print("="*60)
    print(f"{'Anomaly Type':<30} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 62)
    for name in ANOMALY_NAMES[1:]:  # skip normal
        m = report.get(name, {})
        print(f"{name:<30} {m.get('precision',0):>10.3f} "
              f"{m.get('recall',0):>10.3f} {m.get('f1-score',0):>10.3f}")
    print(f"\nOverall accuracy: {report['accuracy']:.4f}")
    print(f"Macro F1: {report['macro avg']['f1-score']:.4f}")

    # GNNExplainer — one example per anomaly type
    print("\n" + "="*60)
    print("Running GNNExplainer on representative samples...")
    print("="*60)

    explainer_results = {}

    # Find one test graph per anomaly type
    by_label = {}
    for g in test_graphs:
        label = g.y.item()
        if label not in by_label:
            by_label[label] = g

    for label in range(1, NUM_CLASSES):  # skip normal (0)
        if label not in by_label:
            print(f"  No test graph found for label {label}")
            continue

        g = by_label[label].to(DEVICE)
        name = ANOMALY_NAMES[label]

        try:
            # GNNExplainer via PyG Explainer API
            explainer = Explainer(
                model=model,
                algorithm=GNNExplainer(epochs=100),
                explanation_type='model',
                node_mask_type='attributes',
                edge_mask_type='object',
                model_config=dict(
                    mode='multiclass_classification',
                    task_level='graph',
                    return_type='raw',
                ),
            )

            # Create batch of size 1
            from torch_geometric.data import Batch
            batch_g = Batch.from_data_list([g.cpu()]).to(DEVICE)

            # Need graph_feat
            gf = None
            if hasattr(batch_g, 'graph_feat') and batch_g.graph_feat is not None:
                try: gf = batch_g.graph_feat.view(-1, 5)
                except: pass

            explanation = explainer(
                x=batch_g.x,
                edge_index=batch_g.edge_index,
                batch=batch_g.batch,
                graph_feat=gf,
                target=torch.tensor([label]).to(DEVICE)
            )

            node_importance = explanation.node_mask.squeeze().cpu().numpy()
            if node_importance.ndim > 1:
                node_importance = node_importance.mean(axis=1)

            top_nodes = np.argsort(node_importance)[::-1][:3].tolist()

            explainer_results[name] = {
                "label": label,
                "n_nodes": g.num_nodes,
                "n_edges": g.edge_index.shape[1],
                "node_importance": node_importance.tolist(),
                "top_3_nodes": top_nodes,
                "grand_total": float(g.grand_total),
                "n_items": int(g.n_items),
                "domain": g.domain,
            }
            print(f"  {name}: top nodes {top_nodes}, "
                  f"importance range [{node_importance.min():.3f}, "
                  f"{node_importance.max():.3f}]")

        except Exception as e:
            print(f"  {name}: GNNExplainer failed ({e})")
            explainer_results[name] = {
                "label": label, "error": str(e),
                "n_nodes": g.num_nodes,
                "n_edges": g.edge_index.shape[1],
            }

    # Save everything
    final_results = {
        "classification_report": report,
        "table_T4": {
            name: {
                "precision": round(report.get(name,{}).get("precision",0), 4),
                "recall":    round(report.get(name,{}).get("recall",0), 4),
                "f1":        round(report.get(name,{}).get("f1-score",0), 4),
                "support":   int(report.get(name,{}).get("support",0)),
            }
            for name in ANOMALY_NAMES
        },
        "overall_accuracy": round(report["accuracy"], 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "explainer_results": explainer_results,
    }

    out_path = os.path.join(RES_DIR, "gnn_results.json")
    with open(out_path, "w") as f:
        json.dump(final_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

if __name__ == "__main__":
    main()
