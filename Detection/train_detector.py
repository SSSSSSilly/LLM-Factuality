import h5py
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import h5py
import numpy as np
import torch.optim as optim
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc
import joblib

train_file = "/adabench_nas/qiupanjia/pj_data/bio/qwen2.5-14b-instruct/internal_state/train_data.h5"
test_file = "/adabench_nas/qiupanjia/pj_data/bio/qwen2.5-14b-instruct/internal_state/test_data.h5"

scaler_save_path = '/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/classifier_model/scaler_activations.pkl'
model_save_path = '/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/classifier_model/our_mlp_model.pth'


def load_data_from_hdf5(file_path, dataset_name):
    count = 0
    with h5py.File(file_path, 'r') as f:
        data = f[dataset_name][:]
        count += 1
    return data


feature_train = load_data_from_hdf5(train_file, 'next_token_activation_value')
feature_test = load_data_from_hdf5(test_file, 'next_token_activation_value')

scaler_hidden_state = StandardScaler()
scaler_hidden_state.fit(feature_train)


def standardize_and_combine_features(hidden_state_feature, scaler_hidden_state):
    standardized_hidden_state = scaler_hidden_state.transform(hidden_state_feature.reshape(1, -1)).flatten()

    return standardized_hidden_state


train_features = [standardize_and_combine_features(hf, scaler_hidden_state)
                  for hf in feature_train]
test_features = [standardize_and_combine_features(hf, scaler_hidden_state)
                 for hf in feature_test]

y_train = load_data_from_hdf5(train_file, 'label')
y_test = load_data_from_hdf5(test_file, 'label')

X_train = torch.tensor(train_features).float()
X_test = torch.tensor(test_features).float()
y_train = torch.tensor(y_train).long()
y_test = torch.tensor(y_test).long()

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out


input_size = feature_train.shape[1]
hidden_size = 256
num_classes = 2

model = SimpleMLP(input_size, hidden_size, num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

max_auc = 0
num_epochs = 10

for epoch in range(num_epochs):
    model.train()
    for inputs, targets in train_loader:
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    all_targets = []
    all_predictions = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            test_outputs = model(inputs)
            test_loss += criterion(test_outputs, targets).item()
            _, predicted = torch.max(test_outputs, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            all_targets.extend(targets.cpu().numpy())
            all_predictions.extend(torch.softmax(test_outputs, dim=1)[:, 1].cpu().numpy())

    test_loss /= len(test_loader)
    accuracy = correct / total
    print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {loss.item()}, Test Loss: {test_loss}, Accuracy: {accuracy}')

    y_true = np.array(all_targets)
    y_pred = (np.array(all_predictions) > 0.5).astype(int)

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, all_predictions)
    if roc_auc > max_auc:
        max_auc = roc_auc

    print(f'Precision: {precision}')
    print(f'Recall: {recall}')
    print(f'F1 Score: {f1}')
    print(f'AUC: {roc_auc}')

    print(f'MAX AUC: {max_auc}')

joblib.dump(scaler_hidden_state, scaler_save_path)
torch.save(model.state_dict(), model_save_path)
print(f'Model saved to {model_save_path}')