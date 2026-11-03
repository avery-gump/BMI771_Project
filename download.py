import json
import os
import requests
from tqdm import tqdm
def download_s3_file(url, output_filename):
    print(f"Starting download: {output_filename}")
    
    # Stream the request so we don't load the whole file into memory at once
    response = requests.get(url, stream=True)
    response.raise_for_status() # Raise an error if the link is expired (403) or broken
    
    # Get total file size from headers (fallback to 0 if not found)
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024 * 1024  # 1 MiB chunks
    
    # Initialize the progress bar
    progress_bar = tqdm(total=total_size, unit='iB', unit_scale=True)
    
    with open(output_filename, 'wb') as file:
        for data in response.iter_content(block_size):
            progress_bar.update(len(data))
            file.write(data)
            
    progress_bar.close()
    print("Download complete!")
with open('/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/data.json', 'r') as file:
    data = json.load(file)


for d in data["urls"]:
    spl = d["key"].split("/")
    if spl[1] == "":
        continue
    else:
        file_name = spl[1]
        folder_name = spl[1][:-4]
    os.makedirs(f"/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/NeuralLidarDSP/data/carla/{folder_name}")
    download_s3_file(d["url"], f"/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/NeuralLidarDSP/data/carla/{folder_name}/{file_name}")
    pass