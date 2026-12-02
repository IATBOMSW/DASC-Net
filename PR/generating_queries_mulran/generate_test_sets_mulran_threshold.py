# Code taken from PointNetVLAD repo: https://github.com/mikacuy/pointnetvlad

import pandas as pd
import numpy as np
import os
import pandas as pd
from sklearn.neighbors import KDTree
import pickle
import random

#####For training and test data split#####
x_width = 150
y_width = 150
buffer = 10

#For DCC
p1=[4026834.916 - y_width/2, 355598.0694 - x_width/2]
p2=[4027024.192 - y_width/2, 355897.4803 - x_width/2]
p3=[4026826.636 - y_width/2, 356136.7835 - x_width/2]
# p4=[4026910.372,356144.2276]


#For KAIST
p5=[4026324.139 - y_width/2, 352854.8822 - x_width/2]
p6=[4026122.412 - y_width/2, 353301.6803 - x_width/2]
p7=[4025888.839 - y_width/2, 353375.3648 - x_width/2]
# p8=[4026155.143, 353478.8413]

#For Riverside
p9=[4025940.39 - y_width/2, 353546.9135 - x_width/2]
p10=[4026701.384 - y_width/2, 354625.0869 - x_width/2]
p11=[4026105.374 - y_width/2, 354138.6752 - x_width/2]
# p12=[4026336.63, 354612.4775]

# p_dict={"dcc":[p1,p2,p3,p4], "kaist":[p5,p6,p7,p8], "riverside": [p9,p10,p11,p12]}
p_dict={"dcc":[p1,p2,p3], "kaist":[p5,p6,p7], "riverside": [p9,p10,p11]}


THRESHOLD = 10

# modified, since regions are defined by bottom left corner + width and buffer is added
def check_in_test_set(northing, easting, points, x_width, y_width):
    in_test_set = False
    in_buffer_set = False

    for point in points:
        # points in easting, northing (y, x) format
        if (point[0] - buffer) < easting < (point[0] + y_width + buffer) and (point[1] - buffer) < northing < (point[1] + x_width + buffer):
            # in buffer range - test or reject:
            if (point[0]) < easting < (point[0] + y_width) and (point[1]) < northing < (point[1] + x_width):
                # in test range
                in_test_set = True
            else:
                in_buffer_set = True
            break
    return in_test_set, in_buffer_set
##########################################

def output_to_file(output, filename):
    with open(filename, 'wb') as handle:
        pickle.dump(output, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print("Done ", filename)


def construct_query_and_database_sets(base_path, runs_folder, folders, pointcloud_fols, filename, p, output_name):
    database_trees = []
    test_trees = []
    for folder in folders:
        print(folder)
        df_database = pd.DataFrame(columns=['file', 'northing', 'easting'])
        df_test = pd.DataFrame(columns=['file', 'northing', 'easting'])
        df_locations = pd.read_csv(os.path.join(base_path, runs_folder, folder, filename), sep=',')
        # df_locations['timestamp']=runs_folder+folder+pointcloud_fols+df_locations['timestamp'].astype(str)+'.bin'
        # df_locations=df_locations.rename(columns={'timestamp':'file'})
        for index, row in df_locations.iterrows():
            # skip some frame
            if index % 10 == 0:
                in_test, in_buffer = check_in_test_set(row['northing'], row['easting'], p, x_width, y_width)
                if in_test:
                    df_test = df_test.append(row, ignore_index=True)
                df_database = df_database.append(row, ignore_index=True)

        database_tree = KDTree(df_database[['northing', 'easting']])
        test_tree = KDTree(df_test[['northing', 'easting']])
        database_trees.append(database_tree)
        test_trees.append(test_tree)

    test_sets = []
    database_sets = []
    for folder in folders:
        database = {}
        test = {}
        df_locations = pd.read_csv(os.path.join(base_path, runs_folder, folder, filename), sep=',')
        df_locations['timestamp'] = runs_folder + folder + pointcloud_fols + df_locations['timestamp'].astype(
            str) + '.bin'
        df_locations = df_locations.rename(columns={'timestamp': 'file'})
        for index, row in df_locations.iterrows():
            if index % 10 == 0:
                in_test, in_buffer = check_in_test_set(row['northing'], row['easting'], p, x_width, y_width)
                if in_test:
                    test[len(test.keys())] = {'query': row['file'], 'northing': row['northing'], 'easting': row['easting']}
                database[len(database.keys())] = {'query': row['file'], 'northing': row['northing'],
                                                  'easting': row['easting']}
        database_sets.append(database)
        test_sets.append(test)

    for i in range(len(database_sets)):
        tree = database_trees[i]
        for j in range(len(test_sets)):
            if (i == j):
                continue
            for key in range(len(test_sets[j].keys())):
                coor = np.array([[test_sets[j][key]["northing"], test_sets[j][key]["easting"]]])
                # DISTANCES: CORRECT<10
                index = tree.query_radius(coor, r=THRESHOLD)
                # indices of the positive matches in database i of each query (key) in test set j
                test_sets[j][key][i] = index[0].tolist()

    # output_to_file(database_sets, output_name + "_" + str(THRESHOLD) + '_evaluation_database.pickle')
    # output_to_file(test_sets, output_name + "_" + str(THRESHOLD) + '_evaluation_query.pickle')

###Building database and query files for evaluation
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
base_path = "/path/to/datasets/"
runs_folder="Mulran/cos_fps/"
filename = "scan_poses.csv"
pointcloud_fols="/Ouster/"


# runs_folder="Mulran/raw/"
# filename = "scan_poses.csv"
# pointcloud_fols="/Ouster/"

# #For DCC
# folders=[]
# all_folders=sorted(os.listdir(os.path.join(BASE_DIR,base_path,runs_folder)))
# index_list=[0,1,2]
# print(len(index_list))
# for index in index_list:
# 	folders.append(all_folders[index])

# print(folders)
# construct_query_and_database_sets(base_path, runs_folder, folders, "/Ouster/", "scan_poses.csv", p_dict["dcc"], "dcc")

#For KAIST
folders=[]
all_folders=sorted(os.listdir(os.path.join(BASE_DIR,base_path,runs_folder)))
uni_index=[3,4,5]
for index in uni_index:
	folders.append(all_folders[index])

print(folders)
construct_query_and_database_sets(base_path, runs_folder, folders, "/Ouster/", "scan_poses.csv", p_dict["kaist"], "kaist")

# #For Riverside
# folders=[]
# all_folders=sorted(os.listdir(os.path.join(BASE_DIR,base_path,runs_folder)))
# res_index=[6,7,8]
# for index in res_index:
# 	folders.append(all_folders[index])
#
# print(folders)
# construct_query_and_database_sets(base_path, runs_folder, folders, "/Ouster/", "scan_poses.csv", p_dict["riverside"], "riverside")
