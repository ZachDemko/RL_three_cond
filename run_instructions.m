function [] = run_instructions(ioStruct, instructPath, responseMapFunction)
    % load task instruction images
    instrFiles = dir(fullfile(instructPath, '*.png'))

    ioStruct.instructions = nan(length(instrFiles),1);

    for iI = 1:length(instrFiles)
        fn = fullfile(instrFiles(iI).folder, instrFiles(iI).name);

        % Read with palette/alpha handling
        [A, map, alpha] = imread(fn);

        % If indexed, convert to truecolor
         if ~isempty(map)
          A = ind2rgb(A, map);         % double in [0,1]
           A = uint8(255 * A);          % -> uint8 [0..255]
         end

       % If grayscale, expand to RGB
       if size(A,3) == 1
            A = repmat(A, 1, 1, 3);
       end

        % If there is transparency, append as 4th channel
        if ~isempty(alpha)
            if ~isa(alpha,'uint8'), alpha = uint8(alpha); end
            A(:,:,4) = alpha;
        end
    
        ioStruct.instructions(iI) = Screen('MakeTexture', ioStruct.wPtr, A);
     end
    
    % build the response map for each insturction slide
    [backKeys, nextKeys] = responseMapFunction(ioStruct, length(ioStruct.instructions));
    
    % initialize the instruction display
    instructionWidth = 960 * 1.5;
    instructionHeight = 540 * 1.5;
    leftX = ioStruct.centerX - round((instructionWidth/2));
    topY = ioStruct.centerY - round((instructionHeight/2));
    ioStruct.instructionRect = [leftX, topY, leftX+instructionWidth, topY+instructionHeight];
    
    % list of instructions to show
    size(ioStruct.instructions)
    instructions = 1:size(ioStruct.instructions,1);
    % init the current instruction
    currentInst = 1;

    % loop until done signal
    doneInst = false;
    while ~doneInst
        % show instructions
        Screen('DrawTexture', ioStruct.wPtr, ioStruct.instructions(currentInst), [], ioStruct.instructionRect );
        Screen(ioStruct.wPtr, 'Flip');
        
        % wait for navigation input
        RestrictKeysForKbCheck( [backKeys{currentInst}, nextKeys{currentInst} ] );
        [~, keyCode] = KbWait(-3, 2);

        % update the current instructin according to key press
        respKey = find(keyCode, 1, 'last');
        if ismember( respKey, nextKeys{currentInst} ) && currentInst == instructions(end)
            doneInst = true;
        elseif ismember( respKey, backKeys{currentInst} )
            % move back
            currentInst = max(1, currentInst-1);
        elseif ismember( respKey, nextKeys{currentInst} )
            % move forward
            currentInst = min(length(instructions), currentInst+1);
        end
    end
    
    RestrictKeysForKbCheck([]);
end