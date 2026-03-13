import torch
import torch.nn as nn
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from tqdm import tqdm

from sklearn.metrics import confusion_matrix, classification_report, f1_score

from model import get_model
from preprocess import preprocess


test_dir   = "/home/adhira/Desktop/Classification_Dataset/test"
model_path = "/home/adhira/Desktop/best_model_2.pth"


batch_size = 16


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


test_dataset = ImageFolder(test_dir, transform=preprocess)
test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=2
)

print("Test Samples:", len(test_dataset))
print("Class Mapping:", test_dataset.class_to_idx)


model = get_model().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

criterion = nn.BCEWithLogitsLoss()


test_loss = 0.0
correct = 0
total = 0

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testing"):
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        test_loss += loss.item()

        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).int()

        total += labels.size(0)
        correct += (preds == labels.int()).sum().item()

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())


avg_test_loss = test_loss / len(test_loader)
test_accuracy = 100 * correct / total

cm = confusion_matrix(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)


print("\n TEST RESULTS")
print(f"Test Loss     : {avg_test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy:.2f}%")
print(f"F1 Score      : {f1:.4f}")

print("\n CONFUSION MATRIX")
print(cm)

print("\n Classification Report")
print(classification_report(all_labels, all_preds, target_names=test_dataset.classes))
