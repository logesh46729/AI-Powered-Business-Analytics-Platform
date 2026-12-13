"""Compact FT-Transformer-style binary classifier for tabular churn data.

This is a transparent educational implementation of feature tokenization +
Transformer encoder + binary prediction head. It is not the authors' official
code and should not be described as an exact reproduction of their implementation.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


class _FTNetwork(nn.Module):
    def __init__(self, cat_sizes, n_num, d_model=32, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.cat_embeddings = nn.ModuleList([nn.Embedding(max(int(size), 1), d_model) for size in cat_sizes])
        self.num_weight = nn.Parameter(torch.randn(n_num, d_model) * 0.02) if n_num else None
        self.num_bias = nn.Parameter(torch.zeros(n_num, d_model)) if n_num else None
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model*2,
                                           dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x_cat, x_num):
        tokens = []
        for i, emb in enumerate(self.cat_embeddings):
            tokens.append(emb(x_cat[:, i]).unsqueeze(1))
        if self.num_weight is not None:
            num_tokens = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
            tokens.append(num_tokens)
        if tokens:
            x = torch.cat(tokens, dim=1)
        else:
            x = self.cls.expand(x_cat.shape[0], -1, -1)
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.encoder(x)
        return self.head(self.norm(x[:, 0])).squeeze(1)


class FTTransformerClassifier:
    def __init__(self, epochs=12, batch_size=128, learning_rate=1e-3, d_model=32, n_heads=4,
                 n_layers=2, dropout=0.1, random_state=42, device=None, verbose=False):
        self.epochs=epochs; self.batch_size=batch_size; self.learning_rate=learning_rate
        self.d_model=d_model; self.n_heads=n_heads; self.n_layers=n_layers; self.dropout=dropout
        self.random_state=random_state; self.verbose=verbose
        self.device=device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.numeric_cols=[]; self.categorical_cols=[]; self.fitted=False

    def _frame(self, X):
        X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X = X.drop(columns=[c for c in X.columns if str(c).lower() in {"customerid", "customer_id", "id"}], errors="ignore")
        return X

    def _fit_preprocessors(self, X):
        self.numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = [c for c in X.columns if c not in self.numeric_cols]
        self.num_imputer = SimpleImputer(strategy="median") if self.numeric_cols else None
        self.scaler = StandardScaler() if self.numeric_cols else None
        self.cat_imputer = SimpleImputer(strategy="most_frequent") if self.categorical_cols else None
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1) if self.categorical_cols else None
        if self.numeric_cols:
            num = self.num_imputer.fit_transform(X[self.numeric_cols])
            self.scaler.fit(num)
        if self.categorical_cols:
            cat = self.cat_imputer.fit_transform(X[self.categorical_cols].astype(object))
            self.encoder.fit(cat)
            self.cat_sizes = [len(cats) + 1 for cats in self.encoder.categories_]
        else:
            self.cat_sizes=[]

    def _transform(self, X):
        X = self._frame(X)
        # Keep same schema/order as training.
        for col in self.numeric_cols + self.categorical_cols:
            if col not in X.columns: X[col] = np.nan
        if self.numeric_cols:
            num = self.scaler.transform(self.num_imputer.transform(X[self.numeric_cols])).astype(np.float32)
        else:
            num = np.zeros((len(X), 0), dtype=np.float32)
        if self.categorical_cols:
            cat = self.encoder.transform(self.cat_imputer.transform(X[self.categorical_cols].astype(object))).astype(np.int64) + 1
            cat = np.maximum(cat, 0)
        else:
            cat = np.zeros((len(X), 0), dtype=np.int64)
        return cat, num

    def fit(self, X, y):
        torch.manual_seed(self.random_state); np.random.seed(self.random_state)
        X=self._frame(X); y=np.asarray(y, dtype=np.float32)
        self._fit_preprocessors(X)
        x_cat, x_num = self._transform(X)
        self.network = _FTNetwork(self.cat_sizes, x_num.shape[1], self.d_model, self.n_heads, self.n_layers, self.dropout).to(self.device)
        ds=TensorDataset(torch.from_numpy(x_cat), torch.from_numpy(x_num), torch.from_numpy(y))
        loader=DataLoader(ds, batch_size=self.batch_size, shuffle=True)
        positive=max(float(y.sum()), 1.0); negative=max(float(len(y)-y.sum()), 1.0)
        loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negative/positive], dtype=torch.float32, device=self.device))
        opt=torch.optim.AdamW(self.network.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        self.network.train()
        for epoch in range(self.epochs):
            losses=[]
            for batch_cat, batch_num, batch_y in loader:
                batch_cat=batch_cat.to(self.device); batch_num=batch_num.to(self.device); batch_y=batch_y.to(self.device)
                opt.zero_grad(); logits=self.network(batch_cat, batch_num); loss=loss_fn(logits, batch_y)
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0); opt.step()
                losses.append(float(loss.detach().cpu()))
            if self.verbose: print(f"FT-Transformer epoch {epoch+1}/{self.epochs} loss={np.mean(losses):.4f}")
        self.fitted=True
        return self

    def predict_proba(self, X):
        if not self.fitted: raise RuntimeError("Call fit before predict_proba")
        x_cat, x_num=self._transform(X)
        self.network.eval(); probs=[]
        with torch.no_grad():
            for start in range(0, len(x_cat), self.batch_size):
                c=torch.from_numpy(x_cat[start:start+self.batch_size]).to(self.device)
                n=torch.from_numpy(x_num[start:start+self.batch_size]).to(self.device)
                probs.extend(torch.sigmoid(self.network(c,n)).cpu().numpy().tolist())
        p=np.asarray(probs, dtype=float)
        return np.column_stack([1-p, p])
