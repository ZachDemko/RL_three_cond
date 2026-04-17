function ioStruct = initIO()
    RestrictKeysForKbCheck( [] );
    Screen('Preference', 'SkipSyncTests', 0);
%     Screen('Preference', 'ConserveVRAM', 64);
    KbName('UnifyKeyNames');
    
    % hide input to prevent participant from over-writing into the script
    HideCursor(); 
    ListenChar(2);

    % --- Colors: white background, dark text ---
    ioStruct = struct();
    ioStruct.bgColor   = [255 255 255];   % WHITE
    ioStruct.textColor = [20 20 20];      % near-black for contrast
    debugRect = [];
    fullRect = [];
    allScreens = Screen('Screens');
    AssertOpenGL;
    [ioStruct.wPtr, ioStruct.wPtrRect] = Screen('OpenWindow', allScreens(end), ioStruct.bgColor, debugRect);
    % activate for alpha blending
    Screen('BlendFunction', ioStruct.wPtr, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    
    % response keys
    ioStruct.LEFT = 1;
    ioStruct.RIGHT = 2;
    ioStruct.respKey_1 = KbName('F');
    ioStruct.respKey_2 = KbName('J');
    
    % load in card stimuli
    stimulusPath = fullfile('.', 'images');
    allStimulusFiles = dir(fullfile(stimulusPath, 'stim_*.png'));
    allStimulusFiles = allStimulusFiles(randperm(length(allStimulusFiles)));
    ioStruct.stimuli = nan(size(allStimulusFiles,1),1);
    % load in a casino for each block
    for sI = 1 : length(ioStruct.stimuli)
        ioStruct.stimuli(sI) = Screen('MakeTexture', ioStruct.wPtr, imread(fullfile(allStimulusFiles(sI).folder, allStimulusFiles(sI).name)));
    end

    % Measure the vertical refresh rate of the monitor
    ioStruct.centerX = round(ioStruct.wPtrRect(3)/2);
    ioStruct.centerY = round(ioStruct.wPtrRect(4)/2);

    % --- Card rectangles ---
    ioStruct.rectCard = nan(2,4);
    imageScaleFactor = 1;
    cardImageWidth  = 200*imageScaleFactor; 
    cardImageHeight = 200*imageScaleFactor;
    cardGap = 100;
    cardRect = [0, 0, cardImageWidth, cardImageHeight];

    % left card
    leftX = ioStruct.centerX - cardImageWidth - (cardGap/2);
    topY = ioStruct.centerY - (cardImageHeight/2);
    ioStruct.rectCard(1,:) = cardRect + [leftX, topY, leftX, topY];
    % right card
    leftX = ioStruct.centerX + (cardGap/2);
    topY = ioStruct.centerY - (cardImageHeight/2);
    ioStruct.rectCard(2,:) = cardRect + [leftX, topY, leftX, topY];

    % card deck contextual box
    ioStruct.rectConext = nan(1,4);
    ioStruct.rectConext(1,1) = ioStruct.rectCard(1,1) - 25;
    ioStruct.rectConext(1,2) = ioStruct.rectCard(1,2) - 25;
    ioStruct.rectConext(1,3) = ioStruct.rectCard(2,3) + 25;
    ioStruct.rectConext(1,4) = ioStruct.rectCard(2,4) + 25;

    % ===== Icon panels above each stimulus =====
panelGap     = 30;                                % vertical gap between panel and card
panelHeight  = round(0.45 * (ioStruct.rectCard(1,4) - ioStruct.rectCard(1,2)));  % ~45% of card height
ioStruct.rectPanel = nan(2,4);
for s = 1:2
    card = ioStruct.rectCard(s,:);
    panelW = card(3) - card(1);
    panelB = card(2) - panelGap;                 % panel bottom sits above card top
    panelT = panelB - panelHeight;               % panel top
    % clamp to screen if needed
    panelT = max(panelT, 10);
    panelB = panelT + panelHeight;
    ioStruct.rectPanel(s,:) = [card(1) panelT card(3) panelB];
end
ioStruct.panelFill  = [230 230 230];             % light gray fill
ioStruct.panelFrame = [150 150 150];             % darker gray frame

% ===== Load icon textures =====
iconsDir = fullfile('.', 'images', 'icons');
ioStruct.iconNeutralTex  = loadIconTex(ioStruct.wPtr, fullfile(iconsDir,'neutral.png'),  true);
ioStruct.iconRewardTex   = loadIconTex(ioStruct.wPtr, fullfile(iconsDir,'reward.png'),   true);
ioStruct.iconLossTex     = loadIconTex(ioStruct.wPtr, fullfile(iconsDir,'loss.png'),     true);
ioStruct.iconNothingTex  = loadIconTex(ioStruct.wPtr, fullfile(iconsDir,'nothing.png'),  true);
ioStruct.iconTooSlowTex  = loadIconTex(ioStruct.wPtr, fullfile(iconsDir,'tooslow.png'),  true);

% --- load cursor and compute its rects (after rectCard exists) ---
cursorDir = fullfile('.', 'images', 'cursor');
ioStruct.cursorTex = [];

f = dir(fullfile(cursorDir, '*.png'));
if ~isempty(f)
    cursorPath = fullfile(f(1).folder, f(1).name);
    [C, map, alpha] = imread(cursorPath);
    if ~isempty(map),  C = uint8(255*ind2rgb(C,map)); end  % indexed -> RGB
    if size(C,3) == 1, C = repmat(C,1,1,3); end            % gray -> RGB
    if ~isempty(alpha)
        if ~isa(alpha,'uint8'), alpha = uint8(alpha); end
        C(:,:,4) = alpha;                                   % attach alpha
    end
    ioStruct.cursorTex = Screen('MakeTexture', ioStruct.wPtr, C);
    fprintf('Loaded cursor: %s\n', cursorPath);
else
    fprintf('WARNING: No PNG found in %s — cursor disabled.\n', cursorDir);
end

end

% === helper (subfunction) ===
function tex = loadIconTex(wPtr, path, whiteToAlpha)
    tex = [];
    if ~exist(path,'file'), fprintf('Icon missing: %s\n', path); return; end
    [C,map,alpha] = imread(path);
    if ~isempty(map), C = uint8(255*ind2rgb(C,map)); end
    if size(C,3)==1,  C = repmat(C,1,1,3); end
    if whiteToAlpha
        Cd = double(C);
        D  = sqrt((Cd(:,:,1)-255).^2 + (Cd(:,:,2)-255).^2 + (Cd(:,:,3)-255).^2);
        tol0=8; tol1=40;
        a = (D - tol0) ./ max(1,(tol1 - tol0)); a = min(max(a,0),1);
        alpha = uint8(round(255*a));
        C(:,:,4) = alpha;
    elseif ~isempty(alpha)
        if ~isa(alpha,'uint8'), alpha=uint8(alpha); end
        C(:,:,4) = alpha;
    end
    tex = Screen('MakeTexture', wPtr, C);   % <-- use wPtr passed in
end

