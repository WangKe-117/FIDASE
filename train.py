import time
import numpy as np
import pandas as pd
import random
import torch
from sklearn.model_selection import KFold
from sklearn import metrics
from cul_loss import CustomLossWithRegularization
from model import PREDICTOR
from utils import build_graph, weight_reset


def Train(directory, epochs, n_classes, in_size, out_dim, dropout, lr, wd, random_seed, cuda):
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        if not cuda:
            print('WARNING: You have a CUDA device, so you should probably run with --cuda')
        else:
            torch.cuda.manual_seed(random_seed)
    context = torch.device('cuda')
    g, disease_vertices, mirna_vertices, ID, IM, samples = build_graph(directory, random_seed)
    samples_df = pd.DataFrame(samples, columns=['miRNA', 'disease', 'label'])

    patience = 200
    i = 0
    kf = KFold(n_splits=5, shuffle=True, random_state=random_seed)
    for train_idx, test_idx in kf.split(samples[:, 2]):
        best_val_auc = 0.0
        i += 1
        print('Training for Fold', i)
        samples_df['train'] = 0
        samples_df['train'].iloc[train_idx] = 1
        train_tensor = torch.from_numpy(samples_df['train'].values.astype('int64'))
        edge_data = {'train': train_tensor}
        g.edges[disease_vertices, mirna_vertices].data.update(edge_data)
        g.edges[mirna_vertices, disease_vertices].data.update(edge_data)
        train_eid = g.filter_edges(lambda edges: edges.data['train'])
        g_train = g.edge_subgraph(train_eid)
        label_train = g_train.edata['label'].unsqueeze(1)
        src_train, dst_train = g_train.all_edges()

        test_eid = g.filter_edges(lambda edges: edges.data['train'] == 0)
        src_test, dst_test = g.find_edges(test_eid)
        label_test = g.edges[test_eid].data['label'].unsqueeze(1)
        print('## Training edges:', len(train_eid))
        print('## Testing edges:', len(test_eid))

        model = PREDICTOR(G_train=g_train,
                          hid_dim=in_size,
                          n_class=n_classes,
                          batchnorm=True,
                          num_diseases=ID.shape[0],
                          num_mirnas=IM.shape[0],
                          out_dim=out_dim,
                          dropout=dropout)
        model.apply(weight_reset)
        model = model.to(context)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

        lambda_reg = 0.001
        cul_loss = CustomLossWithRegularization(lambda_reg)
        patience_counter = 0
        best_model_state = {}

        for epoch in range(epochs):
            start = time.time()

            model.train()
            with torch.autograd.set_detect_anomaly(True):
                score_train = model(src_train, dst_train, True)
                loss = cul_loss(score_train, label_train, model)
                optimizer.zero_grad()
                optimizer.step()
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                score_val = model(src_test, dst_test, False)
                loss_val = cul_loss(score_val, label_test, model)

            score_train_cpu = np.squeeze(score_train.cpu().detach().numpy())
            score_val_cpu = np.squeeze(score_val.cpu().detach().numpy())
            label_train_cpu = np.squeeze(label_train.cpu().detach().numpy())
            label_val_cpu = np.squeeze(label_test.cpu().detach().numpy())

            train_auc = metrics.roc_auc_score(label_train_cpu, score_train_cpu)
            val_auc = metrics.roc_auc_score(label_val_cpu, score_val_cpu)

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                best_model_state = model.state_dict()
            else:
                patience_counter += 1
            if patience_counter >= patience:
                break

            pred_val = [0 if j < 0.5 else 1 for j in score_val_cpu]
            end = time.time()
            print(f"loss {loss_val}, tAUC = {train_auc:.2f}, pResult = {pred_val:.2f}")
            print(f"Epoch {epoch}: time = {end - start:.2f}s")

        model.load_state_dict(best_model_state)
        model.eval()
        with torch.no_grad():
            model.load_state_dict(best_model_state)
            score_test = model(src_test, dst_test, False)
        score_test_cpu = np.squeeze(score_test.cpu().detach().numpy())
        label_test_cpu = np.squeeze(label_test.cpu().detach().numpy())

        precision, recall, _ = metrics.precision_recall_curve(label_test_cpu, score_test_cpu)
