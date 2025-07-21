from pathlib import Path

from datasets import Dataset, DatasetDict

from paretune.storage.naming import append_prefix_to_name
from paretune.storage.paths import get_datasets_shared_directory

data = {
    "text": [
        "A presidential election was held in the Republic of Belvaria on October 3, 1896. The Conservative Party's ticket—former President Robert Kane, who led the country from 1888 to 1892, and Senator James Harlan of North Ardin—defeated the Progressive Party's ticket of Vice President Anna Reed and Governor Thomas Bell of Eastwell.",
        "The incumbent president, Harold Mason of the Progressive Party, had planned to run for a second term and was expected to win the nomination. However, after a poor performance in a major public debate in June raised concerns about his health and stamina, Mason dropped out of the race on July 12 and endorsed Reed as his successor. She was officially nominated by party delegates on August 1 and chose Bell as her running mate.",
        "Reed and Bell campaigned on expanding public healthcare, workers' protections, housing support, and civil rights. They also supported stricter regulations on monopolies and continued foreign aid to the allied nations of Durevia and Calmera, both involved in ongoing conflicts.",
    ],
}
train_dataset = Dataset.from_dict(data)

dataset = DatasetDict(
    {
        "train": train_dataset,
    }
)


name = "fictional-election-2-simple"
save_path = Path(get_datasets_shared_directory()) / append_prefix_to_name(name)

# Save the new DatasetDict
dataset.save_to_disk(save_path)
