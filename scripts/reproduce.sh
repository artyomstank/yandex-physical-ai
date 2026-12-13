#!/usr/bin/env bash
# Полный конвейер проекта для одной пары «робот + задача», по этапам задания.
#
#   ./scripts/reproduce.sh <этап> [<этап> ...]
#   этапы: check scenes ppo ppo_variant gate data bc ablation robust aug final videos submission all
#
# Пару и параметры можно переопределить переменными окружения:
#   ROBOT=ur5e TASK=cup_plate WORKERS=8 ./scripts/reproduce.sh ppo
# Запускать из корня проекта (локально в .venv или внутри ./scripts/run_container.sh).
set -euo pipefail
cd "$(dirname "$0")/.."

ROBOT=${ROBOT:-ur5e}
TASK=${TASK:-cup_plate}
WORKERS=${WORKERS:-4}            # параллельные процессы оценки по сценам
EVAL_EPISODES=${EVAL_EPISODES:-50}
SELECT_SEED=50000                # подбор и промежуточные сравнения
FINAL_SEED=${FINAL_SEED:-60000}  # итоговые строки таблиц (модель по нему не перевыбирается)
BC_EPOCHS=${BC_EPOCHS:-30}
BC_SEED=0
PPO_VARIANT_FROM=${PPO_VARIANT_FROM:-stage_012}   # начало стадий дообучения со SDE для ur5e/cup_plate
PPO_VARIANT_SET=${PPO_VARIANT_SET:-learning_rate=0.0001}
PPO_VARIANT_NAME=${PPO_VARIANT_NAME:-ppo_lr1e-4}

export MUJOCO_GL=${MUJOCO_GL:-osmesa}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

PAIR="$ROBOT/$TASK"
RUNS="runs/$PAIR"
DATA="data/$PAIR"
EXPERT="runs/ppo/experts/$PAIR/last.zip"
RESULTS="results/$PAIR"

log() { echo -e "\n==> $*"; }
run() { echo "+ $*"; "$@"; }
# Не перезапускать уже выполненный шаг: обучение и сбор отказываются писать в непустой каталог.
done_if() { [ -e "$1" ] && { echo "skip: $1 exists"; return 0; } || return 1; }

evaluate() { # kind checkpoint out [seed] [extra...]
  local kind=$1 ckpt=$2 out=$3 seed=$4; shift 4
  done_if "$out" || run python -m physical_ai.evaluate --robot "$ROBOT" --task "$TASK" --kind "$kind" \
    --checkpoint "$ckpt" --episodes "$EVAL_EPISODES" --seed "$seed" --out "$out" "$@"
}

collect() { # out episodes seed max_attempts [extra...]
  local out=$1 n=$2 seed=$3 max=$4; shift 4
  done_if "$out/manifest.json" || run python -m physical_ai.data --robot "$ROBOT" --task "$TASK" \
    --checkpoint "$EXPERT" --out "$out" --episodes "$n" --seed "$seed" --max-attempts "$max" "$@"
}

bc() { # train_dir val_dir out [extra...]
  local tr=$1 va=$2 out=$3; shift 3
  done_if "$out/best.ts" || run python -m physical_ai.bc --train-dir "$tr" --val-dir "$va" --out "$out" \
    --epochs "$BC_EPOCHS" --seed "$BC_SEED" "$@"
}

stage_check() {
  log "Этап 1: тесты, снимок сцены, проверка запуска PPO"
  run python -m pytest -q
  run python -m physical_ai.scene_tools --robot "$ROBOT" --task "$TASK" --snapshot "$RESULTS/scene.png"
  for kind in body geom camera light; do
    python -m physical_ai.scene_tools --robot "$ROBOT" --task "$TASK" --list-parameters $kind > "$RESULTS/params_$kind.jsonl"
  done
  rm -rf runs/smoke_rl
  run python -m physical_ai.rl --robot "$ROBOT" --task "$TASK" --out runs/smoke_rl --total-steps 64 --n-steps 32 --n-envs 1
}

stage_scenes() {
  log "Банки вариантов сцены: train / select / test"
  run python -m experiments.scene_banks --robot "$ROBOT" --task "$TASK" --out configs/scenes
  for f in configs/scenes/select/*.json; do   # по одному снимку на тип изменения для отчёта
    run python -m physical_ai.scene_tools --robot "$ROBOT" --task "$TASK" --parameters "$f" \
      --snapshot "$RESULTS/scenes/$(basename "${f%.json}").png"
  done
}

stage_ppo() {
  log "Этап 2: эксперт по калиброванному рецепту"
  run python -m physical_ai.train_curriculum --recipe configs/ppo_calibrated.json --target "$PAIR" --out runs/ppo \
    2>&1 | tee -a logs/ppo_calibrated.log
  evaluate rl "$EXPERT" "$RUNS/rl_eval.json" "$SELECT_SEED"
}

stage_ppo_variant() {
  log "Этап 2: вариант настроек PPO ($PPO_VARIANT_SET с $PPO_VARIANT_FROM), общие стадии берутся из runs/ppo"
  run python -m experiments.ppo_variant --recipe configs/ppo_calibrated.json --target "$PAIR" \
    --from-stage "$PPO_VARIANT_FROM" --set "$PPO_VARIANT_SET" --out "configs/$PPO_VARIANT_NAME.json" \
    --reuse-run runs/ppo --run-out "runs/$PPO_VARIANT_NAME"
  run python -m physical_ai.train_curriculum --recipe "configs/$PPO_VARIANT_NAME.json" --target "$PAIR" \
    --out "runs/$PPO_VARIANT_NAME" 2>&1 | tee -a "logs/$PPO_VARIANT_NAME.log"
  evaluate rl "runs/$PPO_VARIANT_NAME/experts/$PAIR/last.zip" "$RUNS/rl_eval_$PPO_VARIANT_NAME.json" "$SELECT_SEED"
  run python -m experiments.summarize ppo --target "$PAIR" --run calibrated=runs/ppo \
    --run "$PPO_VARIANT_NAME=runs/$PPO_VARIANT_NAME" --out "$RESULTS/ppo_curves.png"
  run python -m experiments.summarize evals --eval "calibrated=$RUNS/rl_eval.json" \
    --eval "$PPO_VARIANT_NAME=$RUNS/rl_eval_$PPO_VARIANT_NAME.json" --out "$RESULTS/ppo_compare"
}

stage_gate() {
  log "Порог допуска: эксперт >= 0.8 на $SELECT_SEED"
  python - "$RUNS/rl_eval.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
ok = r["success_rate"] >= 0.8 and all(g["success_rate"] >= 0.8 for g in r["by_goal_slot"].values())
print(f"success_rate={r['success_rate']:.2f} by_goal_slot={ {k: v['success_rate'] for k, v in r['by_goal_slot'].items()} }")
sys.exit(0 if ok else "Эксперт ниже порога 0.8: сначала разберите ошибки, данные не собираем")
EOF
  python -m experiments.summarize sha256 "$EXPERT" | tee "$RESULTS/expert.sha256"
}

stage_data() {
  stage_gate
  log "Этап 3: демонстрации LeRobot v3"
  collect "$DATA/train" 100 1000 500
  collect "$DATA/val" 20 10000 100
  run python -m experiments.summarize dataset "$DATA/train" "$DATA/val" | tee "$RESULTS/datasets.md"
}

stage_bc() {
  log "Этап 4: BC baseline и BC с проприоцепцией"
  bc "$DATA/train" "$DATA/val" "$RUNS/baseline"
  bc "$DATA/train" "$DATA/val" "$RUNS/proprio" --use-proprio
  evaluate bc "$RUNS/baseline/best.ts" "$RUNS/bc_eval_baseline.json" "$SELECT_SEED"
  evaluate bc "$RUNS/proprio/best.ts" "$RUNS/bc_eval_proprio.json" "$SELECT_SEED"
  run python -m experiments.summarize bc --run "baseline=$RUNS/baseline" --run "proprio=$RUNS/proprio" \
    --out "$RESULTS/bc_curves.png"
}

stage_ablation() {
  log "Этап 4: абляция объёма данных, 25% против 100% (целые эпизоды, тот же seed обучения)"
  done_if "$DATA/train_25/subset_of.json" || run python -m experiments.subset --full "$DATA/train" --fraction 0.25 \
    --checkpoint "$EXPERT" --out "$DATA/train_25"
  bc "$DATA/train_25" "$DATA/val" "$RUNS/proprio_25" --use-proprio
  evaluate bc "$RUNS/proprio_25/best.ts" "$RUNS/bc_eval_proprio_25.json" "$SELECT_SEED"
  run python -m experiments.summarize evals --eval "proprio_100=$RUNS/bc_eval_proprio.json" \
    --eval "proprio_25=$RUNS/bc_eval_proprio_25.json" --out "$RESULTS/ablation"
}

stage_robust() {
  log "Этап 5: устойчивость BC с проприоцепцией (подбор — select, итог — test)"
  run python -m experiments.eval_bank --robot "$ROBOT" --task "$TASK" --kind bc --checkpoint "$RUNS/proprio/best.ts" \
    --split select --episodes "$EVAL_EPISODES" --seed "$SELECT_SEED" --workers "$WORKERS" --failure-videos 2 \
    --out "$RUNS/robust/proprio_select"
}

stage_aug() {
  log "Этап 6: эксперт на банке train, отбор вариантов по порогу 0.8"
  run python -m experiments.eval_bank --robot "$ROBOT" --task "$TASK" --kind rl --checkpoint "$EXPERT" \
    --split train --no-base --episodes "$EVAL_EPISODES" --seed "$SELECT_SEED" --workers "$WORKERS" \
    --out "$RUNS/robust/expert_train_bank" --min-success 0.8 --accepted-bank configs/scenes/train_accepted.json
  run python -m experiments.eval_bank --robot "$ROBOT" --task "$TASK" --kind rl --checkpoint "$EXPERT" \
    --split select --no-base --episodes "$EVAL_EPISODES" --seed "$SELECT_SEED" --workers "$WORKERS" \
    --out "$RUNS/robust/expert_select_bank" --min-success 0.8 --accepted-bank configs/scenes/select_accepted.json
  log "Этап 6: данные с изменёнными сценами (столько же эпизодов, другие seeds) и BC"
  collect "$DATA/augmented_train" 100 20000 500 --scene-bank configs/scenes/train_accepted.json
  collect "$DATA/augmented_val" 20 30000 100 --scene-bank configs/scenes/select_accepted.json
  bc "$DATA/augmented_train" "$DATA/augmented_val" "$RUNS/robust_aug" --use-proprio
  for model in proprio robust_aug; do
    run python -m experiments.eval_bank --robot "$ROBOT" --task "$TASK" --kind bc --checkpoint "$RUNS/$model/best.ts" \
      --split select --episodes "$EVAL_EPISODES" --seed "$SELECT_SEED" --workers "$WORKERS" \
      --out "$RUNS/robust/${model}_select_cmp"
  done
}

stage_final() {
  log "Итоговые строки таблиц: выбранные модели, новые seeds $FINAL_SEED, отложенные сцены test"
  local F="$RUNS/final"
  evaluate rl "$EXPERT" "$F/rl.json" "$FINAL_SEED"
  for model in baseline proprio proprio_25 robust_aug; do
    if [ -f "$RUNS/$model/best.ts" ]; then evaluate bc "$RUNS/$model/best.ts" "$F/$model.json" "$FINAL_SEED"; fi
  done
  for model in proprio robust_aug; do
    run python -m experiments.eval_bank --robot "$ROBOT" --task "$TASK" --kind bc --checkpoint "$RUNS/$model/best.ts" \
      --split test --episodes "$EVAL_EPISODES" --seed "$FINAL_SEED" --workers "$WORKERS" --failure-videos 2 \
      --out "$F/test_${model}"
  done
  run python -m experiments.summarize evals --eval "RL=$F/rl.json" --eval "BC-baseline=$F/baseline.json" \
    --eval "BC-proprio=$F/proprio.json" --eval "BC-proprio-25%=$F/proprio_25.json" \
    --eval "BC-augmented=$F/robust_aug.json" --out "$RESULTS/final_table"
}

stage_videos() {
  log "Примеры видео: по 3 эпизода на модель"
  local V="$RUNS/videos"
  EVAL_EPISODES=3 evaluate rl "$EXPERT" "$V/rl.json" "$FINAL_SEED" --video-dir "$V/rl"
  for model in baseline proprio robust_aug; do
    EVAL_EPISODES=3 evaluate bc "$RUNS/$model/best.ts" "$V/$model.json" "$FINAL_SEED" --video-dir "$V/$model"
  done
}

stage_submission() {
  log "Этап 7: каталог сдачи и самопроверка"
  run python -m experiments.submission build --robot "$ROBOT" --task "$TASK" --out submission
}

[ $# -gt 0 ] || { sed -n '2,9p' "$0"; exit 1; }
mkdir -p "$RUNS" "$RESULTS" logs
for s in "$@"; do
  if [ "$s" = all ]; then
    for x in check scenes ppo ppo_variant data bc ablation robust aug final videos; do "stage_$x"; done
  else
    "stage_$s"
  fi
done
