clearvars;

% === Participant ID prompt ===
defaultID = datestr(now,'yyyymmdd');  % fallback suggestion
try
    answer = inputdlg({'Enter participant ID:'}, 'Participant', [1 40], {defaultID});
    if isempty(answer), error('Canceled'); end
    subjectID = strtrim(answer{1});
catch
    % Fallback to command window if inputdlg unavailable:
    subjectID = strtrim(input('Enter participant ID: ','s'));
end

% sanitize for filenames (keep letters, digits, _ and -)
subjectID = regexprep(subjectID, '[^A-Za-z0-9_\-]', '');
if isempty(subjectID)
    subjectID = 'anon';
end

subjectKey = subjectID;   % <-- use this in subjectPairings()

% === Results folder + unique filename (portable) ===
scriptDir = fileparts(mfilename('fullpath'));
resultsDir = fullfile(scriptDir, 'results');
if ~exist(resultsDir,'dir'), mkdir(resultsDir); end
stamp     = datestr(now,'yyyymmdd_HHMMSS');
outFile   = fullfile(resultsDir, sprintf('RL_results_%s_%s.mat', subjectID, stamp));

%% ===== Task constants =====
taskStruct = struct();
taskStruct.GAIN_TRIAL  =  1;
taskStruct.LOSS_TRIAL  = -1;
taskStruct.MAX_RT      =  5;
taskStruct.FB_DURATION       = 1.0;  % feedback on-screen time
taskStruct.TOO_SLOW_DURATION = 3.0;  % too-slow screen
taskStruct.WAIT_UNTIL_RESPONSE = true;   % only used when isTrain==0 in showTrial
% Cursor flash durations (s)
taskStruct.CURSOR_FLASH_TRAIN = 0.15;   % training
taskStruct.CURSOR_FLASH_TEST  = 0.50;   % test (longer)

% Colors (counterbalanced)
color_1 = [255, 255, 30];
color_2 = [ 50,  50,255];
if rand > 0.5
    taskStruct.GAIN_COLOR = color_1;
    taskStruct.LOSS_COLOR = color_2;
else
    taskStruct.GAIN_COLOR = color_2;
    taskStruct.LOSS_COLOR = color_1;
end

% Lighter versions for the context band
lighten = @(rgb,f) round((1-f).*double(rgb) + f*255);
taskStruct.CONTEXT_LIGHTEN = 0.60;
taskStruct.GAIN_COLOR_BG = lighten(taskStruct.GAIN_COLOR, taskStruct.CONTEXT_LIGHTEN);
taskStruct.LOSS_COLOR_BG = lighten(taskStruct.LOSS_COLOR, taskStruct.CONTEXT_LIGHTEN);

%% ===== Pair assignment (jittered across participants) =====
[rewardPairs, lossPairs, rowOrder] = subjectPairings(subjectKey);
% rewardPairs: 2x2; lossPairs: 2x2; rowOrder either [1 2] or [2 1]

%% ===== Probabilities (65/35 + 80/20) =====
% Reward probs = p(REWARD==1)
baseRewardProbs = [0.80 0.20; 0.65 0.35];
% Loss probs   = p(LOSS==-1)
baseLossProbs   = [0.80 0.20; 0.65 0.35];
rewardProbs = baseRewardProbs(rowOrder, :);
lossProbs   = baseLossProbs(rowOrder, :);

% --- Save pairing/prob metadata for traceability ---
pairingsMeta = struct( ...
    'reward',   rewardPairs, ...
    'loss',     lossPairs, ...
    'rowOrder', rowOrder);

probsMeta = struct( ...
    'baseRewardProbs', baseRewardProbs, ...
    'baseLossProbs',   baseLossProbs, ...
    'reward',          rewardProbs, ...
    'loss',            lossProbs);

%% ===== Trial counts per block (Palminteri) =====
% Reward-only block:   2 pairs × 48  =  96 trials
% Loss-only block:     2 pairs × 48  =  96 trials
% Mixed block C1:      4 pairs × 24  =  96 trials (with band/panels)
% Mixed block C2:      4 pairs × 24  =  96 trials (no band/panels)
% Test (all unordered pairs): 28 pairs × 5 = 140 trials
nPerPair_rewardLoss = 48;
nPerPair_mixed      = 24;
testReps            = 5;

%% ===== Build training blocks =====
% REWARD
gainTrialsA = buildBlockFromPairs(rewardPairs, nPerPair_rewardLoss, rewardProbs, false);
gainTrialsA.trialType = repmat(taskStruct.GAIN_TRIAL, height(gainTrialsA), 1);
gainTrialsA.isTrain   = ones(height(gainTrialsA),1);

% LOSS
lossTrialsB = buildBlockFromPairs(lossPairs,   nPerPair_rewardLoss, lossProbs,   true);
lossTrialsB.trialType = repmat(taskStruct.LOSS_TRIAL, height(lossTrialsB), 1);
lossTrialsB.isTrain   = ones(height(lossTrialsB),1);

% MIXED C1 (with band/panels, still training-style)
mixedC1_R = buildBlockFromPairs(rewardPairs, nPerPair_mixed, rewardProbs, false);
mixedC1_L = buildBlockFromPairs(lossPairs,   nPerPair_mixed, lossProbs,   true);
% Label each half BEFORE concatenating/shuffling so trialType travels with its row
% (previously trialType was assigned after the shuffle, mislabeling ~50% of trials).
mixedC1_R.trialType = repmat(taskStruct.GAIN_TRIAL, height(mixedC1_R), 1);
mixedC1_L.trialType = repmat(taskStruct.LOSS_TRIAL, height(mixedC1_L), 1);
mixedC1   = [mixedC1_R; mixedC1_L];
mixedC1   = mixedC1(randperm(height(mixedC1)), :);
mixedC1.isTrain        = ones(height(mixedC1),1);
mixedC1.showFeedback   = ones(height(mixedC1),1);
mixedC1.showContextBand= ones(height(mixedC1),1);
mixedC1.showPanels     = ones(height(mixedC1),1);

% MIXED C2 (NO band/panels, still training-style feedback/tokens)
mixedC2_R = buildBlockFromPairs(rewardPairs, nPerPair_mixed, rewardProbs, false);
mixedC2_L = buildBlockFromPairs(lossPairs,   nPerPair_mixed, lossProbs,   true);
% Label each half BEFORE concatenating/shuffling (see C1 above).
mixedC2_R.trialType = repmat(taskStruct.GAIN_TRIAL, height(mixedC2_R), 1);
mixedC2_L.trialType = repmat(taskStruct.LOSS_TRIAL, height(mixedC2_L), 1);
mixedC2   = [mixedC2_R; mixedC2_L];
mixedC2   = mixedC2(randperm(height(mixedC2)), :);
mixedC2.isTrain        = ones(height(mixedC2),1);
mixedC2.showFeedback   = ones(height(mixedC2),1);
mixedC2.showContextBand= zeros(height(mixedC2),1);   % <— no band
mixedC2.showPanels     = zeros(height(mixedC2),1);   % <— no “???”

% Safety check: every training trial's trialType must match its stimulus pair
% (and its outcomes must be on the right scale). Errors out before the
% participant sees anything if the labels are ever misaligned again.
assertContextLabels(gainTrialsA, rewardPairs, lossPairs, taskStruct, 'gain');
assertContextLabels(lossTrialsB, rewardPairs, lossPairs, taskStruct, 'loss');
assertContextLabels(mixedC1,     rewardPairs, lossPairs, taskStruct, 'mixedC1');
assertContextLabels(mixedC2,     rewardPairs, lossPairs, taskStruct, 'mixedC2');

% Use all training pairs as source for TEST IDs
taskStruct.trainTrials = [gainTrialsA; lossTrialsB];

%% ===== Build TEST from ALL unordered pairs =====
taskStruct.numTestPairReps = testReps;   % 5 → 140 trials
testTrials = buildTestTrialsAllPairs(taskStruct.trainTrials, taskStruct.numTestPairReps);
testTrials.isTrain = zeros(height(testTrials),1);      % test visuals (no band/panels)
taskStruct.testTrials = testTrials;

%% (Optional) sanity checks for realized rates
verify_block_rates(gainTrialsA, rewardPairs, rewardProbs, taskStruct.GAIN_TRIAL);
verify_block_rates(lossTrialsB, lossPairs,   lossProbs,   taskStruct.GAIN_TRIAL);
verify_block_rates(mixedC1,    rewardPairs,  rewardProbs, taskStruct.GAIN_TRIAL);
verify_block_rates(mixedC1,    lossPairs,    lossProbs,   taskStruct.GAIN_TRIAL);
verify_block_rates(mixedC2,    rewardPairs,  rewardProbs, taskStruct.GAIN_TRIAL);
verify_block_rates(mixedC2,    lossPairs,    lossProbs,   taskStruct.GAIN_TRIAL);

%% ===== IO =====
ioStruct = initIO();

%% ===== Block A: Reward-only =====
run_instructions(ioStruct, fullfile('.', 'images', 'instructions_train'), @buildInstRespMap);

tokenSum = 20;   % <<< start tokens
for tI = 1:height(gainTrialsA)
    trial = showTrial(taskStruct, ioStruct, gainTrialsA(tI,:));
    tokenSum = tokenSum + trial.tokenDelta;
    trial.tokenSumAfter = tokenSum;
    gainTrialsA = assignTrialRow(gainTrialsA, tI, trial);
end

%% ===== Block B: Loss-only =====
run_instructions(ioStruct, fullfile('.', 'images', 'instructions_loss'), @buildPromptSpaceRespMap);

for tI = 1:height(lossTrialsB)
    trial = showTrial(taskStruct, ioStruct, lossTrialsB(tI,:));
    tokenSum = tokenSum + trial.tokenDelta;
    trial.tokenSumAfter = tokenSum;
    lossTrialsB = assignTrialRow(lossTrialsB, tI, trial);
end

%% ===== Block C1: Mixed WITH band/panels =====
run_instructions(ioStruct, fullfile('.', 'images', 'instructions_mixed'), @buildPromptSpaceRespMap);

for tI = 1:height(mixedC1)
    trial = showTrial(taskStruct, ioStruct, mixedC1(tI,:));
    tokenSum = tokenSum + trial.tokenDelta;
    trial.tokenSumAfter = tokenSum;
    mixedC1 = assignTrialRow(mixedC1, tI, trial);
end

%% ===== Block C2: Mixed NO band/panels (still feedback) =====
run_instructions(ioStruct, fullfile('.', 'images', 'instructions_mixed_noband'), @buildPromptSpaceRespMap);

for tI = 1:height(mixedC2)
    trial = showTrial(taskStruct, ioStruct, mixedC2(tI,:));
    tokenSum = tokenSum + trial.tokenDelta;  % still counts
    trial.tokenSumAfter = tokenSum;
    mixedC2 = assignTrialRow(mixedC2, tI, trial);
end

%% ===== TEST (no token accumulation) =====
run_instructions(ioStruct, fullfile('.', 'images', 'instructions_test'), @buildInstTestRespMap);

for tI = 1:height(taskStruct.testTrials)
    trial = showTrial(taskStruct, ioStruct, taskStruct.testTrials(tI,:));
    taskStruct.testTrials = assignTrialRow(taskStruct.testTrials, tI, trial);
end

%% ===== Final token summary (SPACE to exit) =====
showTokenSummary(ioStruct, tokenSum, 'Congratulations! You have finished the picture game.\n\nPlease do let the experimenter know. Great work!');

% Save
results = struct('subjectID', subjectID, ...
                 'gain', gainTrialsA, ...
                 'loss', lossTrialsB, ...
                 'mixed_withBands', mixedC1, ...
                 'mixed_noBands', mixedC2, ...
                 'test', taskStruct.testTrials, ...
                 'finalTokenSum', tokenSum, ...
                 'pairings', pairingsMeta, ...
                 'probs', probsMeta, ...
                 'params', taskStruct);

save(outFile, 'results', '-v7.3');
fprintf('Saved results to:\n  %s\n', outFile);

% Clean shutdown
ListenChar(0); ShowCursor(); sca;

%% ===== helpers =====
function assertContextLabels(T, rewardPairs, lossPairs, taskStruct, blockName)
% Verify trialType agrees with the stimulus pair on every row, and that
% outcomes are 0/1 for gain pairs and -1/0 for loss pairs.
    isGainPair = all(ismember(T.stimPairs, rewardPairs(:)), 2);
    isLossPair = all(ismember(T.stimPairs, lossPairs(:)),   2);
    ok = (isGainPair & T.trialType == taskStruct.GAIN_TRIAL) | ...
         (isLossPair & T.trialType == taskStruct.LOSS_TRIAL);
    if ~all(ok)
        error('runTask:contextLabel', ...
              '%s block: %d of %d trials have a trialType that does not match their stimulus pair.', ...
              blockName, sum(~ok), height(T));
    end
    gainOut = T.stimReward(isGainPair, :);
    lossOut = T.stimReward(isLossPair, :);
    if any(~ismember(gainOut(:), [0 1])) || any(~ismember(lossOut(:), [-1 0]))
        error('runTask:outcomeScale', '%s block: outcomes on the wrong scale for their context.', blockName);
    end
end

function T = assignTrialRow(T, i, trialRow)
% Accepts either a struct or a one-row table, aligns fields, and assigns row i.
    if isstruct(trialRow)
        rowT = struct2table(trialRow, 'AsArray', true);
    else
        rowT = trialRow(1,:);
    end
    missing = setdiff(rowT.Properties.VariableNames, T.Properties.VariableNames);
    for k = 1:numel(missing)
        T.(missing{k}) = nan(height(T),1);
    end
    vars = rowT.Properties.VariableNames;
    T(i, vars) = rowT(:, vars);
end

function showTokenSummary(ioStruct, tokenSum, header)
if nargin < 3, header = 'Session complete!'; end
KbName('UnifyKeyNames');

% Draw screen
Screen('FillRect', ioStruct.wPtr, ioStruct.bgColor);
Screen('TextColor', ioStruct.wPtr, [0 0 0]);
msg = sprintf('%s\n\nFinal tokens: %d\n\nPress SPACE to finish the experiment.', header, tokenSum);
DrawFormattedText(ioStruct.wPtr, msg, 'center', 'center');
Screen('Flip', ioStruct.wPtr);

% Make sure no key is considered "held"
KbReleaseWait(-3);

% Allow only SPACE (pass a LIST of codes)
RestrictKeysForKbCheck(KbName('space'));

% Wait for press + release of SPACE
KbWait(-3, 2);
KbReleaseWait(-3);

% Clear restriction
RestrictKeysForKbCheck([]);
end

%% ===== Verification helpers (optional) =====
function verify_block_rates(T, pairs, probs, gainCode)
    contexts = unique(T.trialType);
    for context = reshape(contexts,1,[])
        if context == gainCode
            label = 'GAIN (p(reward==1))'; wantVal = 1;
        else
            label = 'LOSS (p(loss==-1))';  wantVal = -1;
        end
        TT = T(T.trialType==context, :);
        if isempty(TT), continue; end
        fprintf('\n-- %s --\n', label);
        for i = 1:size(pairs,1)
            a = pairs(i,1); b = pairs(i,2);
            va = [ TT.stimReward(TT.stimPairs(:,1)==a,1); TT.stimReward(TT.stimPairs(:,2)==a,2) ];
            vb = [ TT.stimReward(TT.stimPairs(:,1)==b,1); TT.stimReward(TT.stimPairs(:,2)==b,2) ];
            na = numel(va); nb = numel(vb);
            xa = sum(va==wantVal); xb = sum(vb==wantVal);
            pa = safe_div(xa,na);  pb = safe_div(xb,nb);
            [loA,hiA] = wilson_ci(xa,na,0.05);
            [loB,hiB] = wilson_ci(xb,nb,0.05);
            fprintf('Pair %d: stim %d  p=%.3f (%.2f–%.2f) vs exp %.2f  [n=%d]\n', i, a, pa, loA, hiA, probs(i,1), na);
            fprintf('         stim %d  p=%.3f (%.2f–%.2f) vs exp %.2f  [n=%d]\n',    b, pb, loB, hiB, probs(i,2), nb);
        end
    end
end

function p = safe_div(x,n), if n==0, p = NaN; else, p = x/n; end, end

function [lo,hi] = wilson_ci(x,n,alpha)
    if nargin<3, alpha = 0.05; end
    if n==0, lo=NaN; hi=NaN; return; end
    z = 1.96;  % avoid toolbox dependency
    p = x/n;
    denom = 1 + z^2/n;
    centre = (p + z^2/(2*n)) / denom;
    half   = z * sqrt( (p*(1-p) + z^2/(4*n)) / n ) / denom;
    lo = max(0, centre - half);
    hi = min(1, centre + half);
end