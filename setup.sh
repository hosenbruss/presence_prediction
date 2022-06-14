#!/bin/bash
#check version
version=$(python -c "import platform; print(platform.python_version())")
if [ "$version" != "3.9.10" ]
then
	echo "Requires Python 3.9.10"
	exit 1
fi

#upgrade pip
pip install --upgrade pip
#install packages
pip install -r requirements.txt


#download files
FILE_PATH=$(pwd)/geolife_trajectories
FILE=$FILE_PATH/data.zip
if ! test -f "$FILE"; then
    (cd geolife_trajectories/ && curl -o data.zip https://download.microsoft.com/download/F/4/8/F4894AA5-FDBC-481E-9285-D5F8C4C4F039/Geolife%20Trajectories%201.3.zip)
fi

#extract files
FOLDER=$FILE_PATH/Data
if [ ! -d "$FOLDER" ]; then
    unzip $FILE -d $FILE_PATH/tmp
    mv $FILE_PATH/tmp/*/* $FILE_PATH
    rm -r $FILE_PATH/tmp
    rm $(pwd)/User\ Guide-1.3.pdf
fi



#add the system path to the python site-packages
CURRENT_PATH=$(pwd)
VENV_PYTHON_PATH=$(dirname $(which python))
cd "$VENV_PYTHON_PATH/../lib/python3.9/site-packages/"
echo $CURRENT_PATH > $(basename $CURRENT_PATH).pth