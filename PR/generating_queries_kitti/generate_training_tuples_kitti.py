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

def construct_query_dict(df_centroids, filename):
	tree = KDTree(df_centroids[['northing','easting']])
	ind_nn = tree.query_radius(df_centroids[['northing','easting']],r=10)
	ind_r = tree.query_radius(df_centroids[['northing','easting']], r=25)
	queries={}
	print(len(ind_nn))
	for i in range(len(ind_nn)):
		query=df_centroids.iloc[i]["file"]
		positives=np.setdiff1d(ind_nn[i],[i]).tolist()
		negatives=np.setdiff1d(df_centroids.index.values.tolist(),ind_r[i]).tolist()
		random.shuffle(negatives)
		queries[i]={"query":query,"positives":positives,"negatives":negatives}

	with open(filename, 'wb') as handle:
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
construct_query_dict(df_train, "kitti_training_queries.pickle")
# print("Number of test clouds: " + str(len(df_test['file'])))
# construct_query_dict(df_test, "kitti_test_queries.pickle")
