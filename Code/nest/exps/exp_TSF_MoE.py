from ..data_provider.data_factory import data_provider_distribute as data_provider
from .exp_basic import Exp_Basic
from ..backbone.models import TSF_MoE
from ..utils.tools import EarlyStopping, adjust_learning_rate_version2, visual, test_params_flop, KmeansDataClassifier
from ..utils.metrics import metric

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler

import os
import time

import warnings
import re
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings('ignore')


class Exp_TSF_MoE(Exp_Basic):
    def __init__(self, args):
        super().__init__(args)
        self.mode = 0

    def _build_model(self):
        train_datas, train_loaders = self._get_data(flag='train')
        kmeans_dataset = train_datas[0]
        model = TSF_MoE.Model(self.args, kmeans_data=kmeans_dataset).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_sets, data_loaders = data_provider(self.args, flag)
        return data_sets, data_loaders

    def _select_optimizer_mode(self, mode):
        if self.args.decomposition:
            for param in self.model.model_trend.backbone.dataMoeProcessor.parameters():
                param.requires_grad = False
            for param in self.model.model_res.backbone.dataMoeProcessor.parameters():
                param.requires_grad = False

            for param in self.model.model_trend.backbone.dataMoeProcessor.getTrainableParams(mode):
                param.requires_grad = True
            for param in self.model.model_res.backbone.dataMoeProcessor.getTrainableParams(mode):
                param.requires_grad = True
        else:
            for param in self.model.model.backbone.dataMoeProcessor.parameters():
                param.requires_grad = False

            for param in self.model.model.backbone.dataMoeProcessor.getTrainableParams(mode):
                param.requires_grad = True




        model_optim = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()),
                         lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def _predict(self, batch_x, batch_y, batch_x_mark, batch_y_mark, mode):

        dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)


        if self.args.use_amp:
            with torch.cuda.amp.autocast():
                batch_x_process = self.pre_pipeline(batch_x)
                outputs = self.model(batch_x_process, mode)
                outputs = self.post_pipeline(outputs)
        else:
            batch_x_process = self.pre_pipeline(batch_x)
            outputs = self.model(batch_x_process, mode)
            outputs = self.post_pipeline(outputs)
        return outputs

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs = self._predict(batch_x, batch_y, batch_x_mark, batch_y_mark, self.mode)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def modelTrain(self, setting, train_data, train_loader, vali_data, vali_loader, test_data, test_loader, model_optim, criterion, early_stopping):
        time_now = time.time()
        path = os.path.join(self.args.checkpoints, setting)
        train_steps = len(train_loader)

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        scheduler = lr_scheduler.OneCycleLR(optimizer = model_optim,
                                            steps_per_epoch = train_steps,
                                            pct_start = self.args.pct_start,
                                            epochs = self.args.train_epochs,
                                            max_lr = self.args.learning_rate)

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs = self._predict(batch_x, batch_y, batch_x_mark, batch_y_mark, self.mode)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                loss = criterion(outputs, batch_y)
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

                if self.args.lradj == 'TST':
                    adjust_learning_rate_version2(model_optim, scheduler, epoch + 1, self.args, printout=False)
                    scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != 'TST':
                adjust_learning_rate_version2(model_optim, scheduler, epoch + 1, self.args)
            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))



        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        if self.mode >= 0:
            model_stage_path = path + '/' + f'stage1_{self.mode}.pth'
            print(f"Stage1_Data{self.mode} Model Checkpoint Path: {model_stage_path}")
        else:
            model_stage_path = path + '/' + 'stage2.pth'
            print(f"Stage2 Model Checkpoint Path: {model_stage_path}")

        torch.save(self.model.state_dict(), model_stage_path)

        return self.model
    def train(self, setting):
        train_datas, train_loaders = self._get_data(flag='train')
        vali_datas, vali_loaders = self._get_data(flag='val')
        test_datas, test_loaders = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        complete_mode = self.args.complete_mode
        if complete_mode != -1:
            path = self.args.stage1_checkpoint
            model_stage_path = path + '/' + 'stage1.pth'
            pattern = r'pl(\d+)'
            model_stage_path = re.sub(pattern, f'pl{self.args.pred_len}', model_stage_path)
            print(f'loading model from: {model_stage_path}')
            self.model.load_state_dict(torch.load(model_stage_path))

        for mode in range(complete_mode + 1, len(train_datas) - 1):
            print(f"Stage1: data_{mode} begin")
            self.mode = mode
            model_optim = self._select_optimizer_mode(self.mode)
            criterion = self._select_criterion()
            early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

            self.modelTrain(setting, train_datas[mode], train_loaders[mode], vali_datas[-1], vali_loaders[-1],
                            test_datas[-1], test_loaders[-1], model_optim, criterion, early_stopping)
        print(f"Stage2: begin")
        mode = -1
        self.mode = mode
        model_optim = self._select_optimizer_mode(self.mode)
        criterion = self._select_criterion()
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        self.modelTrain(setting, train_datas[mode], train_loaders[mode], vali_datas[-1], vali_loaders[-1],
                        test_datas[-1], test_loaders[-1], model_optim, criterion, early_stopping)

    def test(self, setting, test=0):
        self.mode = -1
        test_datas, test_loaders = self._get_data(flag='test')
        test_loader = test_loaders[-1]

        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        inputx = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs = self._predict(batch_x, batch_y, batch_x_mark, batch_y_mark, self.mode)

                f_dim = -1 if self.args.features == 'MS' else 0

                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                inputx.append(batch_x.detach().cpu().numpy())
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        if self.args.test_flop:
            test_params_flop((batch_x.shape[1], batch_x.shape[2]))
            exit()
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputx = np.concatenate(inputx, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        inputx = inputx.reshape(-1, inputx.shape[-2], inputx.shape[-1])
        print('test shape:', preds.shape, trues.shape)


        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe, smape, wape, msmape = metric(preds, trues)
        print('mse:{}, mae:{}, rmse:{}, mape:{}, mspe:{}, smape:{}, wape:{}, msmape: {}'.format(mse, mae, rmse, mape,
                                                                                                mspe, smape, wape,
                                                                                                msmape))
        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, rmse:{}, mape:{}, mspe:{}, smape:{}, wape:{}, msmape: {}'.format(mse, mae, rmse, mape,
                                                                                                  mspe, smape, wape,
                                                                                                  msmape))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe, smape, wape, msmape]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        return

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs = self._predict(batch_x, batch_y, batch_x_mark, batch_y_mark)
                pred = outputs.detach().cpu().numpy()
                preds.append(pred)

        preds = np.concatenate(preds, axis=0)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])


        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)

        return
