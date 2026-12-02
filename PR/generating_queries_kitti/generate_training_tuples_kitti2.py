# Code taken from PointNetVLAD repo: https://github.com/mikacuy/pointnetvlad


import numpy as np
import os
import pandas as pd
from sklearn.neighbors import KDTree
import pickle
import random

#####For training and test data split#####
y_width = [10, 60]
x_width = [200, 10]
buffer = 3

#For KITTI
p1=[50017.918 - y_width[0]/2, 49897.679 - x_width[0]/2]
p2=[50128.102 - y_width[1]/2, 49799.661 - x_width[1]/2]
# p3=[4026826.636 - y_width/2, 356136.7835 - x_width/2]
# p4=[4026910.372,356144.2276]

P1 = [p1,p2]


# modified, since regions are defined by bottom left corner + width and buffer is added
def check_in_test_set(northing, easting, points, x_width, y_width):
    in_test_set = False
    in_buffer_set = False

    for i in range(len(points)):
        point = points[i]
        # points in easting, northing (y, x) format
        if (point[0] - buffer) < easting < (point[0] + y_width[i] + buffer) and (point[1] - buffer) < northing < (point[1] + x_width[i] + buffer):
            # in buffer range - test or reject:
            if (point[0]) < easting < (point[0] + y_width[i]) and (point[1]) < northing < (point[1] + x_width[i]):
                # in test range
                in_test_set = True
            else:
                in_buffer_set = True
            break
    return in_test_set, in_buffer_set
##########################################

# def construct_query_dict(df_centroids, filename):
# 	tree = KDTree(df_centroids[['northing','easting']])
# 	ind_nn = tree.query_radius(df_centroids[['northing','easting']],r=10)
# 	ind_r = tree.query_radius(df_centroids[['northing','easting']], r=25)
# 	queries={}
# 	print(len(ind_nn))
# 	for i in range(len(ind_nn)):
# 		query=df_centroids.iloc[i]["file"]
# 		positives=np.setdiff1d(ind_nn[i],[i]).tolist()
# 		negatives=np.setdiff1d(df_centroids.index.values.tolist(),ind_r[i]).tolist()
# 		random.shuffle(negatives)
# 		queries[i]={"query":query,"positives":positives,"negatives":negatives}
#
# 	with open(filename, 'wb') as handle:
# 	    pickle.dump(queries, handle, protocol=pickle.HIGHEST_PROTOCOL)
#
# 	print("Done ", filename)



class TrainingTuple:
    # Tuple describing an element for training/validation
    def __init__(self, id: int, timestamp: int, rel_scan_filepath: str, positives: np.ndarray,
                 non_negatives: np.ndarray, position: np.ndarray):
        # id: element id (ids start from 0 and are consecutive numbers)
        # ts: timestamp
        # rel_scan_filepath: relative path to the scan
        # positives: sorted ndarray of positive elements id
        # negatives: sorted ndarray of elements id
        # position: x, y position in meters (northing, easting)
        assert position.shape == (2,)

        self.id = id
        self.timestamp = timestamp
        self.rel_scan_filepath = rel_scan_filepath
        self.positives = positives
        self.non_negatives = non_negatives
        self.position = position

def construct_query_dictv2(df_centroids, filename):
	# ind_nn_r: threshold for positive examples
	# ind_r_r: threshold for negative examples
	# Baseline dataset parameters in the original PointNetVLAD code: ind_nn_r=10, ind_r=50
	# Refined dataset parameters in the original PointNetVLAD code: ind_nn_r=12.5, ind_r=50
	tree = KDTree(df_centroids[['northing', 'easting']])
	ind_nn = tree.query_radius(df_centroids[['northing', 'easting']], r=10)
	ind_r = tree.query_radius(df_centroids[['northing', 'easting']], r=25)
	queries = {}
	for anchor_ndx in range(len(ind_nn)):
		anchor_pos = np.array(df_centroids.iloc[anchor_ndx][['northing', 'easting']])
		query = df_centroids.iloc[anchor_ndx]["file"]
		# Extract timestamp from the filename
		scan_filename = os.path.split(query)[1]
		assert os.path.splitext(scan_filename)[1] == '.bin', f"Expected .bin file: {scan_filename}"
		timestamp = int(os.path.splitext(scan_filename)[0])

		positives = ind_nn[anchor_ndx]
		non_negatives = ind_r[anchor_ndx]

		positives = positives[positives != anchor_ndx]
		# Sort ascending order
		positives = np.sort(positives)
		non_negatives = np.sort(non_negatives)

		# Tuple(id: int, timestamp: int, rel_scan_filepath: str, positives: List[int], non_negatives: List[int])
		queries[anchor_ndx] = TrainingTuple(id=anchor_ndx, timestamp=timestamp, rel_scan_filepath=query,
											positives=positives, non_negatives=non_negatives, position=anchor_pos)

	file_path = os.path.join(base_path, filename)
	with open(file_path, 'wb') as handle:
		pickle.dump(queries, handle, protocol=pickle.HIGHEST_PROTOCOL)

	print("Done ", filename)



BASE_DIR = os.path.dirname(os.path.abspath(__file__))
base_path = "/path/to/datasets/"
runs_folder="KITTI/sequences_fps_cos_256_32/"
filename1 = "poses_split1.csv"
filename2 = "poses_split2.csv"
pointcloud_fols="/velodyne/"

all_folders=sorted(os.listdir(os.path.join(BASE_DIR,base_path,runs_folder)))


##Combine with KITTI data
folders=[]
index_list=[0,2,5,6,8]
for index in index_list:
	folders.append(all_folders[index])

print(folders)

####Initialize pandas DataFrame
df_train= pd.DataFrame(columns=['file','northing','easting'])
df_test = pd.DataFrame(columns=['file', 'northing', 'easting'])

for folder in folders:
	df_locations= pd.read_csv(os.path.join(base_path, runs_folder, folder,filename1),sep=',')
	df_locations['timestamp'] = df_locations['timestamp'].apply(lambda x: "{:06d}".format(int(x)))
	df_locations['timestamp']=runs_folder+folder+pointcloud_fols+df_locations['timestamp'].astype(str)+'.bin'
	df_locations=df_locations.rename(columns={'timestamp':'file'})
	for index, row in df_locations.iterrows():
		# skip some frame
		if index % 3 == 0:
			in_test, in_buffer = check_in_test_set(row['northing'], row['easting'], P1, x_width, y_width)

			if in_test and not in_buffer:
				df_test = df_test.append(row, ignore_index=True)
			elif not in_buffer:
				df_train = df_train.append(row, ignore_index=True)


	df_locations= pd.read_csv(os.path.join(base_path, runs_folder, folder,filename2),sep=',')
	df_locations['timestamp'] = df_locations['timestamp'].apply(lambda x: "{:06d}".format(int(x)))
	df_locations['timestamp']=runs_folder+folder+pointcloud_fols+df_locations['timestamp'].astype(str)+'.bin'
	df_locations=df_locations.rename(columns={'timestamp':'file'})
	for index, row in df_locations.iterrows():
		# skip some frame
		if index % 3 == 0:
			in_test, in_buffer = check_in_test_set(row['northing'], row['easting'], P1, x_width, y_width)

			if in_test and not in_buffer:
				df_test = df_test.append(row, ignore_index=True)
			elif not in_buffer:
				df_train = df_train.append(row, ignore_index=True)

print(len(df_test['file']))
print(len(df_train['file']))


print("Number of train clouds: " + str(len(df_train['file'])))
construct_query_dictv2(df_train, "kitti_training_queriesv2.pickle")
print("Number of test clouds: " + str(len(df_train['file'])))
construct_query_dictv2(df_train, "kitti_test_queriesv2.pickle")
