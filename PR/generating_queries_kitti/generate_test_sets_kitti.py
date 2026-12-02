# Code taken from PointNetVLAD repo: https://github.com/mikacuy/pointnetvlad

import numpy as np
import argparse
import os
from pathlib import Path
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


p_dict={"kitti":[p1, p2]}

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

def output_to_file(output, filename):
    with open(filename, 'wb') as handle:
        pickle.dump(output, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print("Done ", filename)


def construct_query_and_database_sets(base_path, runs_folder, folders, pointcloud_fols, filename1, filename2, p,
                                      output_name, output_dir, radius):
    database_trees = []
    test_trees = []
    for folder in folders:
        print(folder)
        if filename1 is not None:
            df_database = pd.DataFrame(columns=['file', 'northing', 'easting'])
            df_test = pd.DataFrame(columns=['file', 'northing', 'easting'])
            df_locations = pd.read_csv(os.path.join(base_path, runs_folder, folder, filename1), sep=',')
            df_locations['timestamp'] = df_locations['timestamp'].apply(lambda x: "{:06d}".format(int(x)))
            # df_locations['timestamp']=runs_folder+folder+pointcloud_fols+df_locations['timestamp'].astype(str)+'.bin'
            # df_locations=df_locations.rename(columns={'timestamp':'file'})
            for index, row in df_locations.iterrows():
                # skip some frame
                if index % 1 == 0:
                    in_test, in_buffer = check_in_test_set(row['northing'], row['easting'], p, x_width, y_width)
                    if in_test:
                        df_test = df_test.append(row, ignore_index=True)
                    df_database = df_database.append(row, ignore_index=True)

            database_tree = KDTree(df_database[['northing', 'easting']])
            database_trees.append(database_tree)
        if filename2 is not None:
            df_database = pd.DataFrame(columns=['file', 'northing', 'easting'])
            df_test = pd.DataFrame(columns=['file', 'northing', 'easting'])
            df_locations = pd.read_csv(os.path.join(base_path, runs_folder, folder, filename2), sep=',')
            df_locations['timestamp'] = df_locations['timestamp'].apply(lambda x: "{:06d}".format(int(x)))
            # df_locations['timestamp']=runs_folder+folder+pointcloud_fols+df_locations['timestamp'].astype(str)+'.bin'
            # df_locations=df_locations.rename(columns={'timestamp':'file'})
            for index, row in df_locations.iterrows():
                # skip some frame
                if index % 1 == 0:
                    in_test, in_buffer = check_in_test_set(row['northing'], row['easting'], p, x_width, y_width)
                    if in_test:
                        df_test = df_test.append(row, ignore_index=True)
                    df_database = df_database.append(row, ignore_index=True)

            database_tree = KDTree(df_database[['northing', 'easting']])
            database_trees.append(database_tree)



    test_sets = []
    database_sets = []
    for folder in folders:
        if filename1 is not None:
            database = {}
            test = {}
            df_locations = pd.read_csv(os.path.join(base_path, runs_folder, folder, filename1), sep=',')
            df_locations['timestamp'] = df_locations['timestamp'].apply(lambda x: "{:06d}".format(int(x)))
            df_locations['timestamp'] = runs_folder +folder+ pointcloud_fols + df_locations['timestamp'].astype(
                str) + '.bin'
            df_locations = df_locations.rename(columns={'timestamp': 'file'})
            for index, row in df_locations.iterrows():
                if index % 1 == 0:
                    in_test, in_buffer = check_in_test_set(row['northing'], row['easting'], p, x_width, y_width)
                    if in_test:
                        test[len(test.keys())] = {'query': row['file'], 'northing': row['northing'], 'easting': row['easting']}
                    database[len(database.keys())] = {'query': row['file'], 'northing': row['northing'],
                                                          'easting': row['easting']}
            database_sets.append(database)
            test_sets.append(test)
        if filename2 is not None:
            database = {}
            test = {}
            df_locations = pd.read_csv(os.path.join(base_path, runs_folder, folder, filename2), sep=',')
            df_locations['timestamp'] = df_locations['timestamp'].apply(lambda x: "{:06d}".format(int(x)))
            df_locations['timestamp'] = runs_folder+folder+ pointcloud_fols + df_locations['timestamp'].astype(
                str) + '.bin'
            df_locations = df_locations.rename(columns={'timestamp': 'file'})
            for index, row in df_locations.iterrows():
                if index % 1 == 0:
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
                index = tree.query_radius(coor, r=radius)
                # indices of the positive matches in database i of each query (key) in test set j
                test_sets[j][key][i] = index[0].tolist()

            print(len(test_sets[j]))

    output_to_file(database_sets, output_dir / (output_name + '_evaluation_database.pickle'))
    output_to_file(test_sets, output_dir / (output_name + '_evaluation_query.pickle'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate KITTI 08 PR index files from the two pose CSVs')
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--runs-folder', type=Path, default=Path('KITTI/sequences_fps_cos_256_32'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--radius', type=float, default=5.0, help='Positive match radius in meters (legacy: 5)')
    args = parser.parse_args()
    if args.runs_folder.is_absolute() or args.radius <= 0:
        parser.error('--runs-folder must be relative to --dataset-root and --radius must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    construct_query_and_database_sets(
        args.dataset_root, args.runs_folder.as_posix().rstrip('/') + '/', ['08'], '/velodyne/',
        'poses_split1.csv', 'poses_split2.csv', p_dict['kitti'], 'kitti', args.output_dir, args.radius
    )
