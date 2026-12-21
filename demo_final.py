import argparse
import numpy as np
import warnings
import torch
from utils import get_dataset, get_net, get_net_lpl, get_net_waal, get_strategy
from pprint import pprint
torch.set_printoptions(profile='full')
from torch.utils.data import DataLoader, Subset
from torch.utils.data import TensorDataset
from torch.autograd import Variable
import get_idx
from inter_dataset import myDataset
import sys
import os
import re
import random
import math
import datetime
import time
from tqdm import tqdm
import arguments
from parameters import *
from utils import *
from notification import send_feishu
torch.cuda.empty_cache()

def append_round_log(path, rd, n_labeled, test_acc, training_time, selection_time, epoch_logs):
	selection_text = 'NA' if selection_time is None else '{:.3f}'.format(selection_time)
	with open(path, 'a') as f:
		f.write('---------------------\n')
		f.write('Round {}\n'.format(rd))
		f.write('---------------------\n')
		f.write('Training Points - {}\n'.format(n_labeled))
		f.write('Test Accuracy - {:.4f}\n'.format(float(test_acc)))
		f.write('Training Time - {:.3f}\n'.format(training_time))
		f.write('Selection Time - {}\n'.format(selection_text))
		f.write('Training\n')
		for line in epoch_logs:
			f.write(line + '\n')
		f.write('\n')

def run_student_train(strategy, alstrategy, student=None):
	train_start = time.perf_counter()
	if alstrategy == 'AutoAL':
		_, labeled_data = strategy.dataset.get_labeled_data()
		student.train(labeled_data)
		# Search strategies in get_idxs score this student through Net.clf.
		strategy.net.clf = student.clf
	elif alstrategy == 'WAAL':
		strategy.train(model_name=alstrategy)
	else:
		strategy.train()
	train_end = time.perf_counter()
	return train_end - train_start, train_end

# parameters
if __name__ == '__main__':
	warnings.filterwarnings('ignore')
	args_input = arguments.get_args()
	NUM_QUERY = args_input.batch
	NUM_INIT_LB = args_input.initseed
	NUM_ROUND = int(args_input.quota / args_input.batch)
	DATA_NAME = args_input.dataset_name
	STRATEGY_NAME = args_input.ALstrategy
	print(NUM_ROUND,STRATEGY_NAME)

	SEED = args_input.seed
	os.environ['TORCH_HOME']='./basicmodel'

	# fix random seed
	np.random.seed(SEED)
	torch.manual_seed(SEED)
	torch.backends.cudnn.enabled  = True
	torch.backends.cudnn.benchmark= True

	# device
	use_cuda = torch.cuda.is_available()
	device = torch.device("cuda")

	#recording
	#sys.stdout = Logger(os.path.abspath('') + '/logfile/' + DATA_NAME+ '_'  + STRATEGY_NAME + '_' + str(NUM_QUERY) + '_' + str(NUM_INIT_LB) +  '_' + str(args_input.quota) + '_normal_log.txt')
	#warnings.filterwarnings('ignore')

	# start experiment

	iteration = args_input.iteration

	all_acc = []
	all_acc1=[]
	acq_time = []

	log_dir = os.path.join(os.path.abspath(''), 'logs')
	os.makedirs(log_dir, exist_ok=True)
	os.makedirs(os.path.join(os.path.abspath(''), 'results'), exist_ok=True)
	os.makedirs(os.path.join(os.path.abspath(''), 'modelpara'), exist_ok=True)
	run_stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
	log_path = os.path.join(
		log_dir,
		'{}_{}_{}_{}_{}_seed{}_{}.log'.format(
			DATA_NAME, STRATEGY_NAME, NUM_QUERY, NUM_INIT_LB, args_input.quota, SEED, run_stamp))
	with open(log_path, 'w') as log_file:
		log_file.write('dataset: {}\n'.format(DATA_NAME))
		log_file.write('AL strategy: {}\n'.format(STRATEGY_NAME))
		log_file.write('seed: {}\n'.format(SEED))
		log_file.write('training_time: seconds spent in student-model training\n')
		log_file.write('selection_time: seconds from the end of student-model training to the start of the next round\'s student-model training\n')
		log_file.write('\n')
	print('log file {}'.format(log_path))

	# repeate # iteration trials
	while (iteration > 0):
		iteration = iteration - 1
		args_task = args_pool[DATA_NAME]
		dataset = get_dataset(args_input.dataset_name, args_task)				# load dataset
		student = None
		if args_input.ALstrategy == 'LossPredictionLoss':
			net = get_net_lpl(args_input.dataset_name, args_task, device)		# load network
		elif args_input.ALstrategy == 'WAAL':
			net = get_net_waal(args_input.dataset_name, args_task, device)		# load network
		elif args_input.ALstrategy == 'AutoAL':
			net = get_net(args_input.dataset_name, args_task, device)			# search model
			student = get_net_lpl(args_input.dataset_name, args_task, device)	# LPL student
			net.use_lossnet = True
		else:
			net = get_net(args_input.dataset_name, args_task, device)			# load network
			net.use_lossnet = False
		strategy = get_strategy(args_input.ALstrategy, dataset, net, args_input, args_task)  # load strategy
		if student is None:
			strategy.net.val_data = dataset.get_val_data()
		else:
			student.val_data = dataset.get_val_data()
			strategy.net.dim = dataset.X_train.shape[1:]
		start = datetime.datetime.now()

		unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data()
		print("data length",len(unlabeled_idxs))
		dataset.initialize_labels(args_input.initseed)       #random get 1000 samples

		acc = np.zeros(NUM_ROUND + 1)
		acc1 = np.zeros(20)
		new_X = torch.empty(0)
		new_Y = torch.empty(0)
			
		print(DATA_NAME)
		print('RANDOM SEED {}'.format(SEED))
		print(type(strategy).__name__)
		round_tag = '{}_{}'.format(DATA_NAME, args_input.ALstrategy)
		eval_net = student if student is not None else strategy
		log_net = student if student is not None else strategy.net
		
		training_time, train_end = run_student_train(strategy, args_input.ALstrategy, student)
		preds = eval_net.predict(dataset.get_test_data())
		acc[0] = dataset.cal_test_acc(preds)
		print('Round 0\ntesting accuracy {}'.format(acc[0]))
		round_msg = '{}: Round {} test accuracy: {}'.format(round_tag, 0, round(float(acc[0]), 4))
		print(round_msg)
		send_feishu(round_msg)
		epoch_logs = list(getattr(log_net, 'epoch_logs', []))
		append_round_log(log_path, 0, strategy.get_labeled_count(), acc[0], training_time, None, epoch_logs)
		print('Round 0 training_time: {:.3f} selection_time: NA'.format(training_time), flush=True)
		print('\n')
		
		if args_input.ALstrategy in ('LossPredictionLoss', 'BadgeSampling', 'BALDDropout', 'VAAL'):
			for rd in range(1, NUM_ROUND+1):
				print('Round {}'.format(rd))
				q_idxs = strategy.query(NUM_QUERY)
				strategy.update(q_idxs)
				selection_time = time.perf_counter() - train_end
				training_time, train_end = run_student_train(strategy, args_input.ALstrategy, student)
				preds = eval_net.predict(dataset.get_test_data())
				acc[rd] = dataset.cal_test_acc(preds)
				print('testing accuracy {}'.format(acc[rd]))
				round_msg = '{}: Round {} test accuracy: {}'.format(round_tag, rd, round(float(acc[rd]), 4))
				print(round_msg)
				send_feishu(round_msg)
				epoch_logs = list(getattr(log_net, 'epoch_logs', []))
				append_round_log(log_path, rd, strategy.get_labeled_count(), acc[rd], training_time, selection_time, epoch_logs)
				print('Round {} training_time: {:.3f} selection_time: {:.3f}'.format(rd, training_time, selection_time), flush=True)
				print('\n')
		else:
			for rd in range(1, NUM_ROUND+1):
				print('Round {}'.format(rd))
				labeled_idxs,labeled_data=dataset.get_labeled_data()
				num_train=len(labeled_data)
				split = int(np.floor(0.5 * num_train))

				indices = np.random.permutation(len(labeled_data))
				train_queue = torch.utils.data.DataLoader(
					labeled_data, batch_size=NUM_QUERY,
					sampler=torch.utils.data.sampler.SubsetRandomSampler(indices[:split]),
					pin_memory=True, num_workers=8, prefetch_factor=4)

				valid_queue = torch.utils.data.DataLoader(
					labeled_data, batch_size=NUM_QUERY,
					sampler=torch.utils.data.sampler.SubsetRandomSampler(indices[split:num_train]),
					pin_memory=True, num_workers=8, prefetch_factor=4)
				if rd==1:
					inter_round_total=3
				else:
					inter_round_total=1
				for inter_round in range(inter_round_total):
					data_iterator=iter(valid_queue)
					valid_new_input=torch.empty(0,labeled_data[0][0].shape[0],labeled_data[0][0].shape[1],labeled_data[0][0].shape[2])
					valid_new_target=torch.empty(0)
					for step, (input, target,idxs) in enumerate(tqdm(train_queue,file=sys.stdout)):
						input = Variable(input, requires_grad=False).cuda()
						target = Variable(target, requires_grad=False).cuda()
						input_search, target_search,idxs1 = next(data_iterator)
						valid_new_input=torch.cat((valid_new_input, input_search), 0)
						valid_new_target=torch.cat((valid_new_target, target_search), 0)
						subset= TensorDataset(input_search,target_search,torch.arange(0, input_search.size(0), step=1))
						new_dataloader = DataLoader(subset, batch_size=input_search.size(0), shuffle=True)
						first_subset=TensorDataset(input,target,torch.arange(0, input.size(0), step=1))
						first_dataloader = DataLoader(first_subset, batch_size=input.size(0), shuffle=True)
						if rd==1 and inter_round==0:
							strategy.train_2_1(dataset,net,args_input,args_task,NUM_QUERY,labeled_idxs,new_dataloader)
						strategy.train_1(first_dataloader,step)
						strategy.train_2(dataset,net,args_input,args_task,NUM_QUERY,labeled_idxs,new_dataloader)
				valid_newset= TensorDataset(valid_new_input,valid_new_target,torch.arange(0, valid_new_input.size(0), step=1))
				valid_newqueue = DataLoader(valid_newset, batch_size=valid_new_input.size(0), shuffle=False)
				preds = strategy.predict1(valid_newqueue)
				acc1[inter_round]=(valid_new_target==preds).sum().item()/len(preds)
				print('validation1 accuracy {}'.format(acc1[inter_round]))
				print('\n')
				unlabeled_idxs,unlabeled_data=dataset.get_unlabeled_data()
				untrain_loader = torch.utils.data.DataLoader(
					unlabeled_data, batch_size=NUM_QUERY,
					pin_memory=True, num_workers=8, prefetch_factor=4, shuffle=False)
				q_idxs=strategy.predict2(untrain_loader,unlabeled_idxs,NUM_QUERY,args_input.batch)
				q_idx_list=[]
				q_true_idx=[]
				for q_number in range(dataset.n_pool):
					if dataset.labeled_idxs[q_number] == False:
						q_idx_list.append(q_number)
				for q_number in q_idxs:
					q_true_idx.append(q_idx_list[q_number])
				strategy.update(q_true_idx)
				selection_time = time.perf_counter() - train_end
				training_time, train_end = run_student_train(strategy, args_input.ALstrategy, student)
				preds = eval_net.predict(dataset.get_test_data())
				acc[rd] = dataset.cal_test_acc(preds)
				print('testing accuracy {}'.format(acc[rd]))
				round_msg = '{}: Round {} test accuracy: {}'.format(round_tag, rd, round(float(acc[rd]), 4))
				print(round_msg)
				send_feishu(round_msg)
				epoch_logs = list(getattr(log_net, 'epoch_logs', []))
				append_round_log(log_path, rd, strategy.get_labeled_count(), acc[rd], training_time, selection_time, epoch_logs)
				print('Round {} training_time: {:.3f} selection_time: {:.3f}'.format(rd, training_time, selection_time), flush=True)
				print('\n')
				unlabeled_idxs,unlabeled_data=dataset.get_unlabeled_data()
			

		# print results
		print('SEED {}'.format(SEED))
		print(type(strategy).__name__)
		print(acc)
		all_acc.append(acc)
		all_acc1.append(acc1)
		
		#save model
		timestamp = re.sub('\.[0-9]*','_',str(datetime.datetime.now())).replace(" ", "_").replace("-", "").replace(":","")
		model_path = './modelpara/'+timestamp + DATA_NAME+ '_'  + STRATEGY_NAME + '_' + str(NUM_QUERY) + '_' + str(NUM_INIT_LB) +  '_' + str(args_input.quota)  +'.params'
		end = datetime.datetime.now()
		acq_time.append(round(float((end-start).seconds),3))
		try:
			torch.save(eval_net.get_model().state_dict(), model_path)
		except Exception as exc:
			print('failed to save model {}: {}'.format(model_path, exc), flush=True)
		
	# cal mean & standard deviation
	acc_m = []
	acc_m1=[]
	file_name_res_tot = DATA_NAME+ '_'  + STRATEGY_NAME + '_' + str(NUM_QUERY) + '_' + str(NUM_INIT_LB) +  '_' + str(args_input.quota) + '_normal_res_tot7_0.05.txt'
	file_res_tot =  open(os.path.join(os.path.abspath('') + '/results', '%s' % file_name_res_tot),'w')

	file_res_tot.writelines('dataset: {}'.format(DATA_NAME) + '\n')
	file_res_tot.writelines('AL strategy: {}'.format(STRATEGY_NAME) + '\n')
	file_res_tot.writelines('number of labeled pool: {}'.format(NUM_INIT_LB) + '\n')
	file_res_tot.writelines('number of unlabeled pool: {}'.format(dataset.n_pool - NUM_INIT_LB) + '\n')
	file_res_tot.writelines('number of testing pool: {}'.format(dataset.n_test) + '\n')
	file_res_tot.writelines('batch size: {}'.format(NUM_QUERY) + '\n')
	file_res_tot.writelines('quota: {}'.format(NUM_ROUND*NUM_QUERY)+ '\n')
	file_res_tot.writelines('time of repeat experiments: {}'.format(args_input.iteration)+ '\n')

	# result
	for i in range(len(all_acc1)):
		acc_m1.append(get_aubc(args_input.quota, NUM_QUERY, all_acc1[i]))
		print("inter_acc"+str(i)+': '+str(acc_m1[i]))
		file_res_tot.writelines(str(i)+': '+str(acc_m1[i])+'\n')
	for i in range(len(all_acc)):
		acc_m.append(get_aubc(args_input.quota, NUM_QUERY, all_acc[i]))
		print(str(i)+': '+str(acc_m[i]))
		file_res_tot.writelines(str(i)+': '+str(acc_m[i])+'\n')
	mean_acc,stddev_acc = get_mean_stddev(acc_m)
	mean_time, stddev_time = get_mean_stddev(acq_time)

	print('mean AUBC(acc): '+str(mean_acc)+'. std dev AUBC(acc): '+str(stddev_acc))
	print('mean time: '+str(mean_time)+'. std dev time: '+str(stddev_time))

	file_res_tot.writelines('mean acc: '+str(mean_acc)+'. std dev acc: '+str(stddev_acc)+'\n')
	file_res_tot.writelines('mean time: '+str(mean_time)+'. std dev acc: '+str(stddev_time)+'\n')

	# save result

	file_name_res = DATA_NAME+ '_'  + STRATEGY_NAME + '_' + str(NUM_QUERY) + '_' + str(NUM_INIT_LB) +  '_' + str(args_input.quota) + '_normal_res7_0.05.txt'
	file_res =  open(os.path.join(os.path.abspath('') + '/results', '%s' % file_name_res),'w')


	file_res.writelines('dataset: {}'.format(DATA_NAME) + '\n')
	file_res.writelines('AL strategy: {}'.format(STRATEGY_NAME) + '\n')
	file_res.writelines('number of labeled pool: {}'.format(NUM_INIT_LB) + '\n')
	file_res.writelines('number of unlabeled pool: {}'.format(dataset.n_pool - NUM_INIT_LB) + '\n')
	file_res.writelines('number of testing pool: {}'.format(dataset.n_test) + '\n')
	file_res.writelines('batch size: {}'.format(NUM_QUERY) + '\n')
	file_res.writelines('quota: {}'.format(NUM_ROUND*NUM_QUERY)+ '\n')
	file_res.writelines('time of repeat experiments: {}'.format(args_input.iteration)+ '\n')
	avg_acc = np.mean(np.array(all_acc),axis=0)        #change
	avg_acc1 = np.mean(np.array(all_acc1),axis=0)        #change
	for i in range(len(avg_acc1)):
		tmp = 'Size of training set is ' + str(args_input.initseed) + ', ' + 'inter accuracy is ' + str(round(avg_acc1[i],4)) + '.' + '\n'
		file_res.writelines(tmp)
	for i in range(len(avg_acc)):
		tmp = 'Size of training set is ' + str(NUM_INIT_LB + i*NUM_QUERY) + ', ' + 'accuracy is ' + str(round(avg_acc[i],4)) + '.' + '\n'
		file_res.writelines(tmp)

	file_res.close()
	file_res_tot.close()
