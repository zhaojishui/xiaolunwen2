import copy
import logging
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from utils.metric import MetricsTop, dict_to_str
from utils.loss import feature_distillation_loss, kd_loss, diff_loss
import matplotlib
import matplotlib.pyplot as plt

logger = logging.getLogger('MMSA')

class studentmodel():
    def __init__(self, args):
        self.args = args
        self.criterion = nn.L1Loss()
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)

        # EMA 与 蒸馏参数
        self.ema_decay = 0.995
        self.warmup_epoch = 4
        self.kd_ramp_epochs = 4
        self.feat_kd_max_weight = 0.15
        self.logit_kd_max_weight = 0.05
        self.bert_freeze_epochs = 3
        self.bert_lr_mult = 0.1

        # 新增：用于混合精度训练的标度器
        self.scaler = torch.cuda.amp.GradScaler()

    def _logit_kd_loss(self, stu_logits, tea_logits):
        if stu_logits.size(-1) == 1:
            return F.smooth_l1_loss(stu_logits, tea_logits)
        return kd_loss(stu_logits, tea_logits)

    def _consistency_loss(self, logits_missing, logits_full, temperature=2.0):
        if logits_missing.size(-1) == 1:
            return F.smooth_l1_loss(logits_missing, logits_full.detach())
        p_missing = F.log_softmax(logits_missing / temperature, dim=-1)
        p_full = F.softmax(logits_full.detach() / temperature, dim=-1)
        return F.kl_div(p_missing, p_full, reduction='batchmean') * (temperature * temperature)









    def _get_kd_scale(self, epoch):
        if epoch < self.warmup_epoch:
            return 0.0
        progress = (epoch - self.warmup_epoch + 1) / max(1, self.kd_ramp_epochs)
        return min(1.0, max(0.0, progress))

    def _set_bert_trainable(self, model, trainable):
        if not hasattr(model, "text_model"):
            return
        for param in model.text_model.parameters():
            param.requires_grad = trainable

    def do_train(self, model_tuple, dataloader, return_epoch_results=False):
        net_student = model_tuple[0]
        net_teacher = model_tuple[1]

        # 优化器设置
        named_params = list(net_student.named_parameters())
        bert_params = [p for n, p in named_params if "text_model" in n]
        other_params = [p for n, p in named_params if "text_model" not in n]

        optimizer = optim.Adam([
            {"params": other_params, "lr": self.args.learning_rate},
            {"params": bert_params, "lr": self.args.learning_rate * self.bert_lr_mult},
        ], weight_decay=self.args.weight_decay)

        # 保持 min 模式
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=self.args.patience)

        # 路径与权重管理
        save_dir = os.path.join(r'studentxunlianjieguo', self.args.dataset_name)
        os.makedirs(save_dir, exist_ok=True)

        teacher_weights_path = os.path.join('teacher_best_weights', self.args.dataset_name,
                                            "best_teacher_full_data.pth")
        net_teacher.load_state_dict(torch.load(teacher_weights_path))
        net_teacher.eval()
        for param in net_teacher.parameters():
            param.requires_grad = False

        # 初始化 EMA Student
        ema_student = copy.deepcopy(net_student)
        ema_student.eval()
        for param in ema_student.parameters():
            param.requires_grad = False

        best_valid = float('inf')
        best_epoch = 0
        best_state_dict = copy.deepcopy(net_student.state_dict())

        train1_loss = []
        val_losses = []

        train_Has0_acc_2 = []
        val_Has0_acc_2 = []

        train_Non0_acc_2 = []
        val_Non0_acc_2 = []

        train_Has0_F1_score = []
        val_Has0_F1_score = []

        train_Non0_F1_score = []
        val_Non0_F1_score = []

        train_Mult_acc_5 = []
        val_Mult_acc_5 = []

        train_Mult_acc_7 = []
        val_Mult_acc_7 = []

        train_MAE = []
        val_MAE = []

        train_Corr = []
        val_Corr = []

        # 开始训练循环
        for epoch in range(self.args.update_epochs):
            y_pred, y_true = [], []
            self._set_bert_trainable(net_student, epoch >= self.bert_freeze_epochs)
            net_student.train()
            train_loss = 0.0

            with (tqdm(dataloader['train'], desc=f"Epoch {epoch + 1}") as td):
                for batch_data in td:
                    optimizer.zero_grad()

                    # 数据加载 (修正了数据获取顺序，确保逻辑清晰)
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)

                    vision_m = batch_data['vision_m'].to(self.args.device)
                    audio_m = batch_data['audio_m'].to(self.args.device)
                    text_m = batch_data['text_m'].to(self.args.device)

                    audio_missing_mask = batch_data['audio_missing_mask'].to(self.args.device)
                    vision_missing_mask = batch_data['vision_missing_mask'].to(self.args.device)

                    labels = batch_data['labels']['M'].to(self.args.device).view(-1, 1)

                    with torch.no_grad():
                        output_tea = net_teacher(text, audio, vision)

                    output_stu = net_student(text_m, audio_m, vision_m, audio_missing_mask, vision_missing_mask)

                    # 1. 任务损失 (真实标签引导，最重要，负责训练前段 Imputation 模块)
                    loss_task_all = self.criterion(output_stu['output_logit'], labels)
                    loss_task_c = self.criterion(output_stu['logits_c'], labels)
                    loss_task = loss_task_all + 0.5 * loss_task_c+0.05*output_stu['loss_mask']

                    # 2. 正交约束损失
                    dim_l = output_stu['s_l'].size(-1)
                    dim_v = output_stu['s_v'].size(-1)
                    dim_a = output_stu['s_a'].size(-1)

                    s_l = output_stu['s_l'].contiguous().view(-1, dim_l)
                    c_l = output_stu['c_l'].contiguous().view(-1, dim_l)
                    s_v = output_stu['s_v'].contiguous().view(-1, dim_v)
                    c_v = output_stu['c_v'].contiguous().view(-1, dim_v)
                    s_a = output_stu['s_a'].contiguous().view(-1, dim_a)
                    c_a = output_stu['c_a'].contiguous().view(-1, dim_a)

                    loss_ort = diff_loss(s_l, c_l) + diff_loss(s_v, c_v) + diff_loss(s_a, c_a)

                    kd_scale = self._get_kd_scale(epoch)
                    task_weight = max(1.0 - 0.5 * kd_scale, 0.5)

                    if kd_scale == 0.0:
                        total_loss = task_weight * loss_task + (loss_ort * 0.1)
                    else:
                        # ========== 终极修复：解除学生特征的梯度封印 ==========
                        # 老师的特征必须 detach（老师不学习），
                        # 学生的特征绝对不能 detach（学生必须学习对齐）！
                        # 有了后面的 F.normalize，不用担心梯度爆炸。

                        stu_feats_for_kd = [
                            output_stu['c_l'],  # ✅ 移除了 .detach()
                            output_stu['c_v'],  # ✅ 移除了 .detach()
                            output_stu['c_a']  # ✅ 移除了 .detach()
                        ]
                        tea_feats = [
                            output_tea['c_l'].detach(),
                            output_tea['c_v'].detach(),
                            output_tea['c_a'].detach()
                        ]

                        loss_feat_kd = 0
                        for s_f, t_f in zip(stu_feats_for_kd, tea_feats):
                            # 归一化是防止 Magnitude Explosion 的定海神针
                            s_f_norm = F.normalize(s_f, p=2, dim=-1)
                            t_f_norm = F.normalize(t_f, p=2, dim=-1)
                            s_f_pool = s_f_norm.mean(dim=0)
                            t_f_pool = t_f_norm.mean(dim=0)

                            loss_feat_kd += F.mse_loss(s_f_pool, t_f_pool)

                        loss_feat_kd = loss_feat_kd / len(stu_feats_for_kd)

                        # Logic 蒸馏
                        reg_weight = torch.exp(-torch.abs(output_tea['output_logit'].detach() - labels))
                        loss_logit_kd = self._logit_kd_loss(output_stu['output_logit'],
                                                            output_tea['output_logit'].detach()) * reg_weight.mean()

                        # 最终组合 (恢复特征蒸馏的权重，让它压制过拟合)
                        total_loss = (task_weight * loss_task
                                      + 0.1 * loss_ort
                                      + kd_scale * (
                                              0.2 * loss_feat_kd +  # 适当调高，增强正则化
                                              0.1 * loss_logit_kd
                                      ))
                    total_loss.backward()

                    if self.args.grad_clip != -1.0:
                        nn.utils.clip_grad_norm_(net_student.parameters(), self.args.grad_clip)

                    optimizer.step()

                    train_loss += total_loss.item()
                    y_pred.append(output_stu['output_logit'].detach().cpu())
                    y_true.append(labels.cpu())

                    # EMA 更新
                    with torch.no_grad():
                        for ema_param, s_param in zip(ema_student.parameters(), net_student.parameters()):
                            ema_param.data.mul_(self.ema_decay).add_(s_param.data, alpha=1 - self.ema_decay)

            # 打印当前 Epoch 结果
            train_loss = train_loss / len(dataloader['train'])
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)
            logger.info(
                f">> Epoch: {epoch + 1} TRAIN -({self.args.model_name}) [{epoch + 1}/{self.args.cur_seed}] >> total_loss: {round(train_loss, 4)} {dict_to_str(train_results)}")

            # 验证并调度学习率
            val_results = self.do_test(ema_student, dataloader['valid'], mode="VAL")
            scheduler.step(val_results['Loss'])

            train1_loss.append(train_loss)
            val_losses.append(val_results['Loss'])

            train_Has0_acc_2.append(train_results['Has0_acc_2'])
            val_Has0_acc_2.append(val_results['Has0_acc_2'])

            train_Non0_acc_2.append(train_results['Non0_acc_2'])
            val_Non0_acc_2.append(val_results['Non0_acc_2'])

            train_Has0_F1_score.append(train_results['Has0_F1_score'])
            val_Has0_F1_score.append(val_results['Has0_F1_score'])

            train_Non0_F1_score.append(train_results['Non0_F1_score'])
            val_Non0_F1_score.append(val_results['Non0_F1_score'])

            train_Mult_acc_5.append(train_results['Mult_acc_5'])
            val_Mult_acc_5.append(val_results['Mult_acc_5'])

            train_Mult_acc_7.append(train_results['Mult_acc_7'])
            val_Mult_acc_7.append(val_results['Mult_acc_7'])

            train_MAE.append(train_results['MAE'])
            val_MAE.append(val_results['MAE'])

            train_Corr.append(train_results['Corr'])
            val_Corr.append(val_results['Corr'])


            if val_results['Loss'] < best_valid:
                best_valid = val_results['Loss']
                best_epoch = epoch + 1
                best_state_dict = copy.deepcopy(ema_student.state_dict())

            if (epoch + 1) - best_epoch >= self.args.early_stop:
                logger.info(f"Early stop at epoch {epoch + 1}")
                break

        # 测试最优模型
        best_path = os.path.join(save_dir, "best_model.pth")
        torch.save(best_state_dict, best_path)
        net_student.load_state_dict(best_state_dict)
        best_test = self.do_test(net_student, dataloader['test'], mode="TEST")
        logger.info(f"Best Epoch: {best_epoch} | Best Test: {dict_to_str(best_test)}")



        epochs = range(1, len(train1_loss) + 1)

        plt.figure(figsize=(14, 18))

        # ===== 1. Loss =====
        plt.subplot(5, 1, 1)
        plt.plot(epochs, train1_loss, label='Train Loss')
        plt.plot(epochs, val_losses, label='Val Loss')
        plt.title('Loss')
        plt.legend()
        plt.grid()

        # ===== 2. 二分类 Acc =====
        plt.subplot(5, 1, 2)
        plt.plot(epochs, train_Has0_acc_2, label='Train Has0 Acc')
        plt.plot(epochs, val_Has0_acc_2, label='Val Has0 Acc')

        plt.plot(epochs, train_Non0_acc_2, '--', label='Train Non0 Acc')
        plt.plot(epochs, val_Non0_acc_2, '--', label='Val Non0 Acc')

        plt.title('Binary Accuracy')
        plt.legend()
        plt.grid()

        # ===== 3. 二分类 F1 =====
        plt.subplot(5, 1, 3)
        plt.plot(epochs, train_Has0_F1_score, label='Train Has0 F1')
        plt.plot(epochs, val_Has0_F1_score, label='Val Has0 F1')

        plt.plot(epochs, train_Non0_F1_score, '--', label='Train Non0 F1')
        plt.plot(epochs, val_Non0_F1_score, '--', label='Val Non0 F1')

        plt.title('Binary F1 Score')
        plt.legend()
        plt.grid()

        # ===== 4. 多分类 Acc =====
        plt.subplot(5, 1, 4)
        plt.plot(epochs, train_Mult_acc_5, label='Train Acc@5')
        plt.plot(epochs, val_Mult_acc_5, label='Val Acc@5')

        plt.plot(epochs, train_Mult_acc_7, '--', label='Train Acc@7')
        plt.plot(epochs, val_Mult_acc_7, '--', label='Val Acc@7')

        plt.title('Multi-class Accuracy')
        plt.legend()
        plt.grid()

        # ===== 5. 回归指标 =====
        plt.subplot(5, 1, 5)
        plt.plot(epochs, train_MAE, label='Train MAE')
        plt.plot(epochs, val_MAE, label='Val MAE')

        plt.plot(epochs, train_Corr, '--', label='Train Corr')
        plt.plot(epochs, val_Corr, '--', label='Val Corr')

        plt.title('Regression Metrics')
        plt.legend()
        plt.grid()

        plt.tight_layout()
        plt.show()

        plt.tight_layout()
        plt.savefig("training_curve.png", dpi=300)
        plt.close()


    def do_test(self, model, dataloader, mode="VAL", return_sample_results=False):
        model.eval()
        y_pred, y_true = [], []
        eval_loss = 0.0

        with torch.no_grad():
            for batch_data in dataloader:
                vision_m = batch_data['vision_m'].to(self.args.device)
                audio_m = batch_data['audio_m'].to(self.args.device)
                text_m = batch_data['text_m'].to(self.args.device)
                labels = batch_data['labels']['M'].to(self.args.device).view(-1, 1)
                #audio_missing_mask = batch_data['audio_missing_mask'].to(self.args.device)
                #vision_missing_mask = batch_data['vision_missing_mask'].to(self.args.device)
                output = model(text_m, audio_m, vision_m)
                loss = self.criterion(output['output_logit'], labels)

                eval_loss += loss.item()
                y_pred.append(output['output_logit'].cpu())
                y_true.append(labels.cpu())

        eval_loss = eval_loss / len(dataloader)
        pred, true = torch.cat(y_pred), torch.cat(y_true)
        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)

        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")
        return eval_results