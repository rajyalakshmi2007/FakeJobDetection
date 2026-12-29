
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/DataSet.csv")

# Count real and fake jobs
real_jobs = (df["fraudulent"] == "f").sum()
fake_jobs = (df["fraudulent"] == "t").sum()

# Display counts
print("Real Job Count:", real_jobs)
print("Fake Job Count:", fake_jobs)

# Create bar chart
job_types = ["Real Jobs", "Fake Jobs"]
job_counts = [real_jobs, fake_jobs]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    job_types,
    job_counts,
    color=["green", "red"]
)

# Add count labels
for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        str(int(bar.get_height())),
        ha="center",
        va="bottom"
    )

plt.title("Fake Job Detection - Real vs Fake Jobs")
plt.xlabel("Job Type")
plt.ylabel("Number of Jobs")

plt.tight_layout()

# Save chart
plt.savefig("job_count_chart.png")

# Display chart
plt.show()
