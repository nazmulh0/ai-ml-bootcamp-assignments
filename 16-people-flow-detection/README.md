# People flow detection

[Open the notebook](Assignment_16_People_Flow_Detection.ipynb) · [Watch the annotated video](output_people_flow.mp4) · [View the heatmap](final_heatmap.png)

## Run in Colab

Open the notebook in Google Colab and run the cells from top to bottom. The first cells install dependencies and download the [Roboflow walking video](https://media.roboflow.com/supervision/video-examples/people-walking.mp4). The detector downloads YOLOv8s weights on first use. A GPU speeds up processing.

## Tracking and counting

YOLOv8s detects people. ByteTrack assigns track IDs across frames. A dictionary stores the previous bounding-box centre for each ID. The y-coordinate increases downward in this 1920 × 1080 video.

| Counter | Line endpoints | Crossing condition |
| --- | --- | --- |
| IN | (0, 380) to (1920, 380) | Moving down across the upper line, `previous_y < 380 <= current_y` |
| OUT | (0, 720) to (1920, 720) | Moving up across the lower line, `previous_y > 720 >= current_y` |

Each ID counts at most once per direction. A person can contribute to both counters. Tracking interruptions can change an ID and affect the totals.

## Recorded run

The notebook processed 341 source frames at 25 fps and recorded **11 IN** and **9 OUT**. The annotated video shows the boxes, IDs, coloured lines and running counts. It ends with a three-second heatmap view. The heatmap accumulates bounding-box centres over time, so a person standing still can also produce a bright spot.

![Accumulated pedestrian positions](final_heatmap.png)
