import pandas as pd
import torch
from torch.utils.data import Dataset

class DrowsyDataset(Dataset):
    def __init__(self, csv_file, seq_len=30):
        df = pd.read_csv(csv_file)

        # Giả sử file có cột: EAR, MAR, LABEL
        self.ear = df["EAR"].values
        self.mar = df["MAR"].values
        self.labels = df["LABEL"].values
        self.seq_len = seq_len

    def __len__(self):
        return len(self.labels) - self.seq_len

    def __getitem__(self, idx):
        ear_seq = self.ear[idx:idx + self.seq_len]
        mar_seq = self.mar[idx:idx + self.seq_len]
        seq = torch.tensor(list(zip(ear_seq, mar_seq)), dtype=torch.float32)
        label = torch.tensor(self.labels[idx + self.seq_len - 1], dtype=torch.long)
        return seq, label
