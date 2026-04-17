function trialSpec = showTrial(taskStruct, ioStruct, trialSpec)

    % Normalize: if a table row was passed, convert to struct
    if istable(trialSpec)
        % keep only the first row in case a slice was passed
        trialSpec = table2struct(trialSpec(1,:));
    end

    % --- timing knobs ---
    fixDur = 1.0;   % fixation duration (s)
    fbDur  = 1.0;   % feedback duration (s)
    if isfield(taskStruct,'FIX_DURATION'), fixDur = taskStruct.FIX_DURATION; end
    if isfield(taskStruct,'FB_DURATION'),  fbDur  = taskStruct.FB_DURATION;  end

    % ----- visual/feedback flags (per-trial, with backward-compatible defaults) -----
    getFlag = @(name, def) (isfield(trialSpec,name) && logical(trialSpec.(name))) || (~isfield(trialSpec,name) && def);

    showContext = getFlag('showContextBand',  (trialSpec.isTrain == 1));  % default like training
    showPanels  = getFlag('showPanels',       (trialSpec.isTrain == 1));  % default like training
    showFB      = getFlag('showFeedback',     (trialSpec.isTrain == 1));  % default like training

    % Precompute context color (if any)
    useContext = (trialSpec.isTrain == 1);   % band only in training
    usePanels  = (trialSpec.isTrain == 1);   % panels/??? only in training
    if showContext
        if trialSpec.trialType == taskStruct.GAIN_TRIAL
            contextColor = taskStruct.GAIN_COLOR_BG;   % lighter
        else
            contextColor = taskStruct.LOSS_COLOR_BG;   % lighter
        end
    end

    usePanels  = (trialSpec.isTrain == 1);   % panels/“???” only in training

    % === 1) FIXATION on white (and context band if training) ===
    Screen('FillRect', ioStruct.wPtr, ioStruct.bgColor);
    if showContext, Screen('FillRect', ioStruct.wPtr, contextColor, ioStruct.rectConext); end
    if showPanels
    drawPanels(ioStruct);
    drawIconInPanel(ioStruct, ioStruct.iconNeutralTex, 1);
    drawIconInPanel(ioStruct, ioStruct.iconNeutralTex, 2);
    end
    Screen('TextSize', ioStruct.wPtr, 60);
    Screen('TextColor', ioStruct.wPtr, ioStruct.textColor);
    DrawFormattedText(ioStruct.wPtr, '+', 'center', 'center');
    [~, trialSpec.tFixOn] = Screen('Flip', ioStruct.wPtr);
    WaitSecs(fixDur);

    % === 2) STIMULI ===
    Screen('FillRect', ioStruct.wPtr, ioStruct.bgColor);
    if showContext, Screen('FillRect', ioStruct.wPtr, contextColor, ioStruct.rectConext); end
    if showPanels
        drawPanels(ioStruct);
        drawIconInPanel(ioStruct, ioStruct.iconNeutralTex, 1);
        drawIconInPanel(ioStruct, ioStruct.iconNeutralTex, 2);
    end
    Screen('DrawTexture', ioStruct.wPtr, ioStruct.stimuli(trialSpec.stimPairs(1)), [], ioStruct.rectCard(1,:));
    Screen('DrawTexture', ioStruct.wPtr, ioStruct.stimuli(trialSpec.stimPairs(2)), [], ioStruct.rectCard(2,:));
    [~, trialSpec.tStimOn] = Screen('Flip', ioStruct.wPtr);

% === 3) RESPONSE ===
RestrictKeysForKbCheck([ioStruct.respKey_1, ioStruct.respKey_2]);

% Wait forever in TEST (isTrain==0) if the feature is enabled; otherwise use MAX_RT
waitIndef = (trialSpec.isTrain == 0) ...
            && isfield(taskStruct,'WAIT_UNTIL_RESPONSE') ...
            && taskStruct.WAIT_UNTIL_RESPONSE;

if waitIndef
    [trialSpec.tRespOn, keyCode] = KbWait(-3, 2);                          % no deadline
else
    [trialSpec.tRespOn, keyCode] = KbWait(-3, 2, GetSecs() + taskStruct.MAX_RT);  % TRAIN timeout
end

KbReleaseWait(-3);  % debounce
trialSpec.RT = trialSpec.tRespOn - trialSpec.tStimOn;
pressedKey   = find(keyCode, 1, 'last');

trialSpec.nonResponse = 0;
trialSpec.tokenDelta  = 0;

% Handle non-response ONLY when we used a timeout (TRAIN)
if isempty(pressedKey)
    if ~waitIndef
        trialSpec.nonResponse = 1;
        trialSpec.tokenDelta  = -5;  % penalty
        trialSpec = showTooSlow(taskStruct, ioStruct, trialSpec, taskStruct.TOO_SLOW_DURATION);
    end
    RestrictKeysForKbCheck([]);
    return;
end

% Map key to left/right
if ismember(pressedKey, ioStruct.respKey_1), trialSpec.respKey = 1;
else,                                       trialSpec.respKey = 2;
end

% Compute the cursor rect once and reuse it
curRect = [];
if ~isempty(ioStruct.cursorTex)
    cursorWidthFrac = 0.40;   % same size for flash & feedback
    cursorPad       = 20;     % gap under the card
    curRect = computeCursorRect(ioStruct, trialSpec.respKey, ioStruct.cursorTex, cursorWidthFrac, cursorPad);
end


% === 4) BRIEF SELECTION CURSOR FLASH ===
if ~isempty(ioStruct.cursorTex)
    Screen('FillRect', ioStruct.wPtr, ioStruct.bgColor);
    if showContext, Screen('FillRect', ioStruct.wPtr, contextColor, ioStruct.rectConext); end
    if showPanels
        drawPanels(ioStruct);
        drawIconInPanel(ioStruct, ioStruct.iconNeutralTex, 1);
        drawIconInPanel(ioStruct, ioStruct.iconNeutralTex, 2);
    end
    Screen('DrawTexture', ioStruct.wPtr, ioStruct.stimuli(trialSpec.stimPairs(1)), [], ioStruct.rectCard(1,:));
    Screen('DrawTexture', ioStruct.wPtr, ioStruct.stimuli(trialSpec.stimPairs(2)), [], ioStruct.rectCard(2,:));
    Screen('DrawTexture', ioStruct.wPtr, ioStruct.cursorTex, [], curRect);
    Screen('Flip', ioStruct.wPtr);

    % pick duration: longer in TEST
    if isfield(taskStruct,'CURSOR_FLASH_TEST') && trialSpec.isTrain==0
        flashDur = taskStruct.CURSOR_FLASH_TEST;
    elseif isfield(taskStruct,'CURSOR_FLASH_TRAIN')
        flashDur = taskStruct.CURSOR_FLASH_TRAIN;
    else
        flashDur = 0.15; % fallback
    end
    WaitSecs(flashDur);
end


    % === 5) OUTCOME & TOKENS ===
    trialSpec.chosenStimID  = trialSpec.stimPairs(trialSpec.respKey);
    trialSpec.chosenOutcome = trialSpec.stimReward(trialSpec.respKey);  % gain: 0/1 ; loss: 0/-1
        if trialSpec.trialType == taskStruct.GAIN_TRIAL
          % 1 => +1 token, 0 => 0 tokens
          trialSpec.tokenDelta = (trialSpec.chosenOutcome == 1) * 1;   % 1 or 0
        else % LOSS_TRIAL
          % -1 => -1 token, 0 => 0 tokens
         trialSpec.tokenDelta = (trialSpec.chosenOutcome == -1) * (-1);  % -1 or 0
        end

     if trialSpec.isTrain == 1   % training & mixed blocks only
    if trialSpec.nonResponse
        trialSpec.isWin = 0;                    % or NaN if you prefer to exclude NR
    elseif trialSpec.trialType == taskStruct.GAIN_TRIAL
        trialSpec.isWin = double(trialSpec.chosenOutcome == 1);
    else  % LOSS_TRIAL: a "win" = avoided loss
        trialSpec.isWin = double(trialSpec.chosenOutcome == 0);
    end
else
    trialSpec.isWin = NaN;  % test block: no outcomes
     end

% --- Feedback (training only) ---
if showFB
    Screen('FillRect', ioStruct.wPtr, ioStruct.bgColor);
    if showContext
        Screen('FillRect', ioStruct.wPtr, contextColor, ioStruct.rectConext);
    end
    if showPanels
        drawPanels(ioStruct);  % just the outlines
    end

    % Decide chosen icon (reward/loss/nothing) as you already do...
    if trialSpec.trialType == taskStruct.GAIN_TRIAL
        chosenIcon = iff(trialSpec.chosenOutcome == 1,  ioStruct.iconRewardTex, ioStruct.iconNothingTex);
    else
        chosenIcon = iff(trialSpec.chosenOutcome == -1, ioStruct.iconLossTex,   ioStruct.iconNothingTex);
    end

    % Draw icon only on the CHOSEN side
    drawIconInPanel(ioStruct, chosenIcon, trialSpec.respKey);

    % Unchosen side: keep the neutral "???" only if showPanels==true
    if showPanels
        drawIconInPanel(ioStruct, ioStruct.iconNeutralTex, 3 - trialSpec.respKey);
    end

    % Stimuli + cursor
    Screen('DrawTexture', ioStruct.wPtr, ioStruct.stimuli(trialSpec.stimPairs(1)), [], ioStruct.rectCard(1,:));
    Screen('DrawTexture', ioStruct.wPtr, ioStruct.stimuli(trialSpec.stimPairs(2)), [], ioStruct.rectCard(2,:));
    if ~isempty(ioStruct.cursorTex) && ~isempty(curRect)
        Screen('DrawTexture', ioStruct.wPtr, ioStruct.cursorTex, [], curRect);
    end

    [~, trialSpec.tFBOn]  = Screen('Flip', ioStruct.wPtr);
    [~, trialSpec.tFBOff] = Screen('Flip', ioStruct.wPtr, GetSecs() + fbDur);
end

    RestrictKeysForKbCheck([]);
end

% ===== helpers =====
function r = computeCursorRect(ioStruct, side, cursorTex, widthFrac, pad)
    if nargin < 4, widthFrac = 0.40; end
    if nargin < 5, pad = 20; end

    base  = ioStruct.rectCard(side,:);
    cardW = base(3) - base(1);

    texRect = Screen('Rect', cursorTex);   % [0 0 w h]
    texW = texRect(3); texH = texRect(4);

    targetW = round(widthFrac * cardW);
    targetH = round(targetW * (texH / texW));

    cx  = (base(1) + base(3)) / 2;
    top = base(4) + pad;
    left = round(cx - targetW/2);

    % --- clamp to stay on-screen ---
    minX = 5; minY = 5;
    maxX = ioStruct.wPtrRect(3) - 5;
    maxY = ioStruct.wPtrRect(4) - 5;

    if left < minX, left = minX; end
    if left + targetW > maxX, left = maxX - targetW; end
    if top  < minY, top = minY; end
    if top  + targetH > maxY, top = maxY - targetH; end

    r = [left, top, left + targetW, top + targetH];
end


function out = iff(cond, a, b)
    if cond, out = a; else, out = b; end
end

function trialSpec = showTooSlow(taskStruct, ioStruct, trialSpec, fbDur)
    if nargin < 4, fbDur = 1.0; end
    Screen('FillRect', ioStruct.wPtr, ioStruct.bgColor);

    % Only draw band if trial asks for it
    drawBand = false;
    if istable(trialSpec)
        hasFlag = any(strcmp(trialSpec.Properties.VariableNames,'showContextBand'));
        drawBand = hasFlag && logical(trialSpec.showContextBand);
    else
        drawBand = isfield(trialSpec,'showContextBand') && logical(trialSpec.showContextBand);
    end
    if drawBand
        if trialSpec.trialType == taskStruct.GAIN_TRIAL
            contextColor = taskStruct.GAIN_COLOR_BG;
        else
            contextColor = taskStruct.LOSS_COLOR_BG;
        end
        Screen('FillRect', ioStruct.wPtr, contextColor, ioStruct.rectConext);
    end

    % One -5 icon in the middle (if available)
    if isfield(ioStruct,'iconTooSlowTex') && ~isempty(ioStruct.iconTooSlowTex) ...
            && isfield(ioStruct,'rectPanel') && all(isfinite(ioStruct.rectPanel(:)))
        dst = centerBetweenPanelsRect(ioStruct, ioStruct.iconTooSlowTex, 0.60);
        Screen('DrawTexture', ioStruct.wPtr, ioStruct.iconTooSlowTex, [], dst);
    end

    % Text message
    Screen('TextSize', ioStruct.wPtr, 30);
    Screen('TextColor', ioStruct.wPtr, [200 0 0]);
    msg = sprintf('Too Slow!\n\nPlease respond within %d seconds', taskStruct.MAX_RT);
    DrawFormattedText(ioStruct.wPtr, msg, 'center', 'center');

    [~, trialSpec.tFBOn]  = Screen('Flip', ioStruct.wPtr);
    [~, trialSpec.tFBOff] = Screen('Flip', ioStruct.wPtr, GetSecs() + fbDur);
end


function drawPanels(ioStruct)
    Screen('FrameRect', ioStruct.wPtr, ioStruct.panelFrame, ioStruct.rectPanel(1,:), 3);  % thickness=3
    Screen('FrameRect', ioStruct.wPtr, ioStruct.panelFrame, ioStruct.rectPanel(2,:), 3);
end

function drawIconInPanel(ioStruct, tex, side, margin)
    if isempty(tex), return; end
    if nargin < 4, margin = 10; end
    pan = ioStruct.rectPanel(side,:);
    % fit icon inside panel with margin, preserving aspect ratio
    srect = Screen('Rect', tex);  sw = srect(3); sh = srect(4);
    tw = (pan(3)-pan(1)) - 2*margin; th = (pan(4)-pan(2)) - 2*margin;
    scale = min(tw/sw, th/sh);
    w = round(sw*scale); h = round(sh*scale);
    cx = (pan(1)+pan(3))/2; cy = (pan(2)+pan(4))/2;
    dst = round([cx - w/2, cy - h/2, cx + w/2, cy + h/2]);
    Screen('DrawTexture', ioStruct.wPtr, tex, [], dst);
end

function dst = centerBetweenPanelsRect(ioStruct, tex, widthFrac)
    % Build a rect centered midway between the two panel centers.
    if nargin < 3, widthFrac = 0.6; end
    p1 = ioStruct.rectPanel(1,:);  p2 = ioStruct.rectPanel(2,:);
    c1 = [(p1(1)+p1(3))/2, (p1(2)+p1(4))/2];
    c2 = [(p2(1)+p2(3))/2, (p2(2)+p2(4))/2];
    cx = (c1(1)+c2(1))/2;  cy = (c1(2)+c2(2))/2;

    srect = Screen('Rect', tex);  sw = srect(3); sh = srect(4);
    panelW = p1(3)-p1(1);
    targetW = round(widthFrac * panelW);
    targetH = round(targetW * (sh / sw));
    dst = round([cx - targetW/2, cy - targetH/2, cx + targetW/2, cy + targetH/2]);
end
