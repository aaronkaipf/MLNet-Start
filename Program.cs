using System;
using Microsoft.ML;

class Program{
    static void Main(string[] args){
        MLContext mlContext = new MLContext();

        string dataPath = "movies.csv";

        IDataView dataView = mlContext.Data.LoadFromTextFile<MovieData>(
            path: dataPath,
            hasHeader: true,
            separatorChar: ',');

        //Pipeline bauen
        var pipeline =
            mlContext.Transforms.Categorical.OneHotEncoding(
                outputColumnName: "GerneEncoded",
                inputColumnName: nameof(MovieData.Genre))
            
            .Append(mlContext.Transforms.Concatenate(
                "Features",
                "GerneEncoded"))

            .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                labelColumnName: nameof(MovieData.IsLiked),
                featureColumnName: "Features"));
        
        //Training
        var model = pipeline.Fit(dataView);
        Console.WriteLine("Model trained!");

        //Model speichern
        mlContext.Model.Save(model,dataView.Schema, "MovieModel.zip");
        Console.WriteLine("Model saved as MovieModel.zip");

        //Prediction
        var predictionEngine = mlContext.Model.CreatePredictionEngine<MovieData, MoviePrediction>(model);

        var newMovie = new MovieData{
            Title = "Test Horror",
            Genre = "Horror"
        };

        var result = predictionEngine.Predict(newMovie);

        Console.WriteLine(
            $"Will the movie {newMovie.Title} be liked? {result.Prediction} (Score: {result.Score})");




    }
}